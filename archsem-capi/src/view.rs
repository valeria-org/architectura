//! Flatten RTL fragments and CFGs into the `#[repr(C)]` records.
//!
//! A view is built once and is immutable afterwards, so every pointer it hands
//! out stays valid for the view's lifetime. Variable-length storage lives in
//! boxed slices and `CString`s, whose heap buffers do not move when the owning
//! collections grow.

use std::collections::HashMap;
use std::ffi::{c_char, CString};
use std::fmt::Write as _;
use std::ptr;
use std::sync::OnceLock;

use architectura::ir::{
    BasicBlock, CfgTarget, Completion, ConvertKind, Fragment, Function, Node, Terminator, ValueId,
};
use architectura::record::ActionRecorder;
use architectura_core::{
    AddrSpace, AtomicOp, BinOp, CmpOp, ControlDestination, ControlGuard, ControlSuccessor,
    ControlSuccessorRole, ControlTarget, ControlTransferInner, ControlTransferKind,
    DecodeTransitionIntent, FpOp, MayFaultPolicy, MemoryAccessRequest, MemoryEndian, RegisterDesc,
    RegisterRole, RegisterWritePolicy, SemanticControl, UnOp,
};

use crate::abi::{self, ValueIndex, NO_VALUE};
use crate::lift::{InsnMeta, LiftedFunction, LiftedInstruction};
use crate::names::Namer;
use crate::platform::Platform;

/// Owned C strings, deduplicated by content.
#[derive(Default)]
pub(crate) struct Strings {
    owned: Vec<CString>,
    index: HashMap<String, usize>,
}

impl Strings {
    pub(crate) fn intern(&mut self, text: &str) -> *const c_char {
        if let Some(&slot) = self.index.get(text) {
            return self.owned[slot].as_ptr();
        }
        // Interior NULs cannot cross the boundary; no rendered name contains one.
        let owned = CString::new(text.replace('\0', "\u{FFFD}")).expect("NULs were replaced");
        let pointer = owned.as_ptr();
        self.index.insert(text.to_string(), self.owned.len());
        self.owned.push(owned);
        pointer
    }
}

fn slice_ptr<T>(slice: &[T]) -> *const T {
    if slice.is_empty() {
        ptr::null()
    } else {
        slice.as_ptr()
    }
}

fn count(len: usize) -> u32 {
    u32::try_from(len).expect("fragment collections are bounded well below u32::MAX")
}

fn value(id: ValueId) -> ValueIndex {
    id.0
}

/// One lifted instruction's semantics (or one repeat body/latch fragment).
pub struct FragmentView {
    fragment: Fragment,
    pub(crate) namer: Namer,
    /// The platform whose registers the fragment names, when known.
    pub(crate) platform: Option<Platform>,
    /// What the view was built from besides the fragment, so an optimized
    /// copy can be rebuilt with the same facts.
    address: Option<u64>,
    meta: Option<InsnMeta>,
    /// Dependency records, computed on first use.
    pub(crate) dependencies: OnceLock<Result<crate::analysis::Dependencies, String>>,
    /// Typed per-node records, computed on first use.
    details: OnceLock<crate::details::NodeDetails>,
    records: OnceLock<crate::records::NodeRecords>,
    program: Option<&'static architectura_core::SemProgram>,
    semantics: OnceLock<CString>,
    info: abi::FragmentInfo,
    pub(crate) native_fp: Option<abi::Aarch64NativeFp>,
    nodes: Box<[abi::Node]>,
    control: abi::Control,
    // Backing storage for the pointers above.
    _ids: Vec<Box<[ValueIndex]>>,
    _limbs: Vec<Box<[u64]>>,
    successors: Box<[abi::Successor]>,
    _strings: Strings,
    text: OnceLock<CString>,
    json: OnceLock<Result<CString, String>>,
}

impl FragmentView {
    pub(crate) fn from_instruction(lifted: LiftedInstruction) -> Self {
        let LiftedInstruction {
            namer,
            platform,
            address,
            meta,
            fragment,
        } = lifted;
        Self::build(namer, Some(platform), fragment, Some(address), Some(&meta))
    }

    /// A view of `fragment` with the same instruction facts as this one.
    pub(crate) fn rebuild(&self, fragment: Fragment) -> Self {
        Self::build(
            self.namer,
            self.platform,
            fragment,
            self.address,
            self.meta.as_ref(),
        )
    }

    fn build(
        namer: Namer,
        platform: Option<Platform>,
        fragment: Fragment,
        built_address: Option<u64>,
        meta: Option<&InsnMeta>,
    ) -> Self {
        let mut strings = Strings::default();
        let mut ids = Vec::new();
        let mut limbs = Vec::new();

        let address = built_address.or(fragment.source_address);
        let mnemonic = meta
            .map(|meta| meta.mnemonic.as_str())
            .or(fragment.mnemonic.as_deref())
            .unwrap_or("");
        let info = abi::FragmentInfo {
            address: address.unwrap_or(0),
            length: meta.map_or(0, |meta| meta.length),
            has_address: u8::from(address.is_some()),
            reserved: [0; 3],
            mnemonic: strings.intern(mnemonic),
            disassembly: strings.intern(meta.map_or("", |meta| meta.disassembly.as_str())),
            flow: meta.map_or(abi::FLOW_OTHER, |meta| meta.flow),
            coverage: meta.map_or(abi::COVERAGE_UNKNOWN, |meta| meta.coverage),
            semantic_row: strings.intern(meta.map_or("", |meta| meta.semantic_row.as_str())),
            provider: strings.intern(meta.map_or("", |meta| meta.provider)),
            fidelity: strings.intern(meta.map_or("", |meta| meta.fidelity.as_str())),
            profiles: strings.intern(meta.map_or("", |meta| meta.profiles.as_str())),
        };
        let native_fp = meta
            .and_then(|m| m.native_fp)
            .map(|fp| abi::Aarch64NativeFp {
                operation: strings.intern(fp.operation.mnemonic()),
                encoding: fp.encoding,
                fpcr_mask: fp.fpcr_mask,
                element_bits: fp.element_bits,
                lanes: fp.lanes,
            });
        let program = meta.and_then(|meta| meta.program);

        let nodes = fragment
            .nodes
            .iter()
            .map(|node| flatten_node(namer, &fragment, node, &mut strings, &mut ids, &mut limbs))
            .collect::<Box<[_]>>();

        let next_address = address.map(|address| address + u64::from(info.length));
        let (control, successors) = flatten_control(&fragment.control, next_address, &mut strings);

        Self {
            fragment,
            namer,
            platform,
            address: built_address,
            meta: meta.cloned(),
            dependencies: OnceLock::new(),
            details: OnceLock::new(),
            records: OnceLock::new(),
            program,
            semantics: OnceLock::new(),
            info,
            native_fp,
            nodes,
            control,
            _ids: ids,
            _limbs: limbs,
            successors,
            _strings: strings,
            text: OnceLock::new(),
            json: OnceLock::new(),
        }
    }

    pub(crate) fn fragment(&self) -> &Fragment {
        &self.fragment
    }

    pub fn info(&self) -> &abi::FragmentInfo {
        &self.info
    }

    pub fn nodes(&self) -> &[abi::Node] {
        &self.nodes
    }

    /// Typed per-node records.
    pub(crate) fn details(&self) -> &crate::details::NodeDetails {
        self.details
            .get_or_init(|| crate::details::NodeDetails::build(&self.fragment))
    }

    /// Typed records of what nodes render as `detail` text.
    pub(crate) fn records(&self) -> &crate::records::NodeRecords {
        self.records
            .get_or_init(|| crate::records::NodeRecords::build(self.namer, &self.fragment))
    }

    pub fn value_bits(&self) -> &[u16] {
        &self.fragment.value_bits
    }

    pub fn control(&self) -> &abi::Control {
        &self.control
    }

    pub fn text(&self) -> *const c_char {
        self.text
            .get_or_init(|| {
                CString::new(render_fragment(self).replace('\0', "\u{FFFD}"))
                    .expect("NULs were replaced")
            })
            .as_ptr()
    }

    /// The semantic program the instruction's row runs, rendered, or empty.
    pub fn semantics(&self) -> *const c_char {
        self.semantics
            .get_or_init(|| {
                let text = self.program.map_or_else(String::new, |program| {
                    architectura_core::display_sem_program(program).to_string()
                });
                CString::new(text.replace('\0', "\u{FFFD}")).expect("NULs were replaced")
            })
            .as_ptr()
    }

    pub fn json(&self) -> Result<*const c_char, String> {
        self.json
            .get_or_init(|| {
                let mut recorder = ActionRecorder::new();
                let control = self
                    .fragment
                    .replay(&mut recorder)
                    .map_err(|error| format!("fragment replay failed: {error:?}"))?;
                let record = recorder
                    .finish(control)
                    .map_err(|error| format!("record admission failed: {error:?}"))?;
                let json = serde_json::to_string_pretty(&record)
                    .map_err(|error| format!("serialization failed: {error}"))?;
                CString::new(json).map_err(|error| error.to_string())
            })
            .as_ref()
            .map(|json| json.as_ptr())
            .map_err(Clone::clone)
    }

    fn register_text(&self, reg: &abi::Register) -> String {
        // SAFETY: every register record in this view points at an interned,
        // NUL-terminated string owned by `self._strings`.
        unsafe { std::ffi::CStr::from_ptr(reg.name) }
            .to_string_lossy()
            .into_owned()
    }
}

// ─── nodes ───────────────────────────────────────────────────────────────

fn flatten_node(
    namer: Namer,
    fragment: &Fragment,
    node: &Node,
    strings: &mut Strings,
    ids: &mut Vec<Box<[ValueIndex]>>,
    limbs_storage: &mut Vec<Box<[u64]>>,
) -> abi::Node {
    let mut store_ids = |values: &[ValueId]| -> *const ValueIndex {
        if values.is_empty() {
            return ptr::null();
        }
        let boxed: Box<[ValueIndex]> = values.iter().copied().map(value).collect();
        let pointer = boxed.as_ptr();
        ids.push(boxed);
        pointer
    };
    let outputs = node.outputs();
    let inputs = node.inputs();
    let bits = outputs
        .first()
        .and_then(|output| fragment.value_bits.get(output.0 as usize))
        .copied()
        .unwrap_or(0);
    let mut flat = abi::Node {
        kind: abi::NODE_COMMIT,
        op: abi::OP_NONE,
        op_name: ptr::null(),
        bits,
        reserved: 0,
        lane: 0,
        outputs: store_ids(&outputs),
        output_count: count(outputs.len()),
        input_count: count(inputs.len()),
        inputs: store_ids(&inputs),
        constant: 0,
        limbs: ptr::null(),
        limb_count: 0,
        error_code: NO_VALUE,
        reg: abi::Register::NONE,
        memory: abi::Memory::NONE,
        detail: ptr::null(),
    };
    let op = |code: u32, name: String, flat: &mut abi::Node, strings: &mut Strings| {
        flat.op = code;
        flat.op_name = strings.intern(&name);
    };

    match node {
        Node::Const { value, .. } => {
            flat.kind = abi::NODE_CONST;
            flat.constant = *value;
        }
        Node::WideConst { limbs, .. } => {
            flat.kind = abi::NODE_WIDE_CONST;
            flat.constant = limbs.first().copied().unwrap_or(0);
            let boxed: Box<[u64]> = limbs.clone().into_boxed_slice();
            flat.limbs = slice_ptr(&boxed);
            flat.limb_count = count(boxed.len());
            limbs_storage.push(boxed);
        }
        Node::OpaqueValue { .. } => flat.kind = abi::NODE_OPAQUE_VALUE,
        Node::Choice { spec, .. } => {
            flat.kind = abi::NODE_CHOICE;
            flat.detail = strings.intern(&format!("{spec:?}"));
        }
        Node::ReadReg { reg, .. } => {
            flat.kind = abi::NODE_READ_REG;
            flat.reg = register(namer, *reg, strings);
        }
        Node::BinOp { op: binop, .. } => {
            flat.kind = abi::NODE_BINOP;
            op(binop_code(*binop), format!("{binop:?}"), &mut flat, strings);
        }
        Node::UnOp { op: unop, .. } => {
            flat.kind = abi::NODE_UNOP;
            op(unop_code(*unop), format!("{unop:?}"), &mut flat, strings);
        }
        Node::Compare { op: cmp, .. } => {
            flat.kind = abi::NODE_COMPARE;
            op(cmp_code(*cmp), format!("{cmp:?}"), &mut flat, strings);
        }
        Node::Convert { kind, .. } => {
            flat.kind = abi::NODE_CONVERT;
            let code = match kind {
                ConvertKind::Zext => abi::CONVERT_ZEXT,
                ConvertKind::Sext => abi::CONVERT_SEXT,
                ConvertKind::Trunc => abi::CONVERT_TRUNC,
            };
            op(code, format!("{kind:?}"), &mut flat, strings);
        }
        Node::Select { .. } => flat.kind = abi::NODE_SELECT,
        Node::ExtractElement { lane, .. } => {
            flat.kind = abi::NODE_EXTRACT_ELEMENT;
            flat.lane = *lane;
        }
        Node::InsertElement { lane, .. } => {
            flat.kind = abi::NODE_INSERT_ELEMENT;
            flat.lane = *lane;
        }
        Node::Load { request, .. } => {
            flat.kind = abi::NODE_LOAD;
            flat.memory = memory(request, strings);
        }
        Node::LoadCond { request, .. } => {
            flat.kind = abi::NODE_LOAD_COND;
            flat.memory = memory(request, strings);
        }
        Node::LoadTry { request, .. } => {
            flat.kind = abi::NODE_LOAD_TRY;
            flat.memory = memory(request, strings);
        }
        Node::Store { request, .. } => {
            flat.kind = abi::NODE_STORE;
            flat.memory = memory(request, strings);
        }
        Node::StoreCond { request, .. } => {
            flat.kind = abi::NODE_STORE_COND;
            flat.memory = memory(request, strings);
        }
        Node::ProbeWrite { request, .. } => {
            flat.kind = abi::NODE_PROBE_WRITE;
            flat.memory = memory(request, strings);
        }
        Node::WriteReg { reg, policy, .. } | Node::WriteRegCond { reg, policy, .. } => {
            flat.kind = if matches!(node, Node::WriteRegCond { .. }) {
                abi::NODE_WRITE_REG_COND
            } else {
                abi::NODE_WRITE_REG
            };
            flat.reg = register(namer, *reg, strings);
            flat.bits = reg.bits;
            let code = match policy {
                RegisterWritePolicy::Default => abi::WRITE_POLICY_DEFAULT,
                RegisterWritePolicy::Merge => abi::WRITE_POLICY_MERGE,
                RegisterWritePolicy::ZeroUpper => abi::WRITE_POLICY_ZERO_UPPER,
            };
            op(code, format!("{policy:?}"), &mut flat, strings);
        }
        Node::IndexedRegisterRead { bank, .. } | Node::IndexedRegisterWrite { bank, .. } => {
            flat.kind = if matches!(node, Node::IndexedRegisterRead { .. }) {
                abi::NODE_INDEXED_REGISTER_READ
            } else {
                abi::NODE_INDEXED_REGISTER_WRITE
            };
            flat.reg = register(
                namer,
                RegisterDesc::new(bank.base(), bank.element_bits()),
                strings,
            );
            flat.lane = u32::from(bank.count());
            flat.detail = strings.intern(&format!("{bank:?}"));
        }
        Node::FpUnary {
            kind,
            round,
            round_source,
            control,
            ..
        } => {
            flat.kind = abi::NODE_FP_UNARY;
            flat.op_name = strings.intern(&fp_unary_name(*kind, *round));
            flat.detail = strings.intern(&format!(
                "round_source={round_source:?}, control={control:?}"
            ));
        }
        Node::FpCompare { pred, .. } => {
            flat.kind = abi::NODE_FP_COMPARE;
            flat.op_name =
                strings.intern(&format!("fp.cmp.{}", format!("{pred:?}").to_lowercase()));
        }
        Node::FpBinOpStatus {
            op: fpop,
            round,
            round_source,
            control,
            ..
        } => {
            flat.kind = abi::NODE_FP_BINOP_STATUS;
            op(
                fpop_code(*fpop),
                format!("fp.{fpop:?}.status.{round:?}"),
                &mut flat,
                strings,
            );
            flat.detail = strings.intern(&format!(
                "round_source={round_source:?}, control={control:?}"
            ));
        }
        Node::FpBinOp { op: fpop, .. } => {
            flat.kind = abi::NODE_FP_BINOP;
            op(fpop_code(*fpop), format!("{fpop:?}"), &mut flat, strings);
        }
        Node::FpFma {
            round,
            round_source,
            control,
            ..
        } => {
            flat.kind = abi::NODE_FP_FMA;
            flat.op = abi::FPOP_FMA;
            flat.op_name = strings.intern(&format!("fma.{round:?}"));
            flat.detail = strings.intern(&format!(
                "round_source={round_source:?}, control={control:?}"
            ));
        }
        Node::FpFmaStatus {
            round,
            round_source,
            control,
            ..
        } => {
            flat.kind = abi::NODE_FP_FMA_STATUS;
            flat.op = abi::FPOP_FMA;
            flat.op_name = strings.intern(&format!("fma.status.{round:?}"));
            flat.detail = strings.intern(&format!(
                "round_source={round_source:?}, control={control:?}"
            ));
        }
        Node::Intrinsic { descriptor, .. } | Node::IntrinsicMulti { descriptor, .. } => {
            flat.kind = abi::NODE_INTRINSIC;
            flat.op_name = strings.intern(descriptor.identity.name.as_str());
            flat.detail = strings.intern(&format!("{descriptor:?}"));
        }
        Node::AtomicRmw {
            op: atomic, event, ..
        } => {
            flat.kind = abi::NODE_ATOMIC_RMW;
            op(
                atomic_code(*atomic),
                format!("{atomic:?}"),
                &mut flat,
                strings,
            );
            flat.memory = memory(event.request(), strings);
        }
        Node::AtomicCmpxchg { event, .. } => {
            flat.kind = abi::NODE_ATOMIC_CMPXCHG;
            flat.memory = memory(event.request(), strings);
            if event.descriptor().writeback_on_failure {
                flat.op_name = strings.intern("writeback_on_failure");
            }
        }
        Node::LoadExcl { event, .. } => {
            flat.kind = abi::NODE_LOAD_EXCLUSIVE;
            flat.memory = memory(event.request(), strings);
        }
        Node::StoreExcl { event, .. } => {
            flat.kind = abi::NODE_STORE_EXCLUSIVE;
            flat.memory = memory(event.request(), strings);
        }
        Node::Fence { request } => {
            flat.kind = abi::NODE_FENCE;
            flat.detail = strings.intern(&format!("{request:?}"));
        }
        Node::ClearReservation { reservation } => {
            flat.kind = abi::NODE_CLEAR_RESERVATION;
            flat.constant = u64::from(reservation.0);
            flat.op_name = strings.intern("clear_reservation");
            flat.detail = strings.intern(&format!("local monitor {}", reservation.0));
        }
        Node::Commit => flat.kind = abi::NODE_COMMIT,
        Node::Fault { kind } => {
            flat.kind = abi::NODE_FAULT;
            flat.op_name = strings.intern(kind.name);
            flat.detail = strings.intern(&format!("{kind:?}"));
        }
        Node::TrapIf {
            kind, error_code, ..
        } => {
            flat.kind = abi::NODE_TRAP_IF;
            flat.op_name = strings.intern(kind.name);
            flat.detail = strings.intern(&format!("{kind:?}"));
            flat.error_code = error_code.map_or(NO_VALUE, value);
        }
        Node::Require { reason, .. } => {
            flat.kind = abi::NODE_REQUIRE;
            flat.op_name = strings.intern(reason);
            flat.detail = strings.intern(reason);
        }
    }
    flat
}

pub(crate) fn register(namer: Namer, reg: RegisterDesc, strings: &mut Strings) -> abi::Register {
    abi::Register {
        cid: reg.id.cid,
        offset: reg.id.offset,
        bits: reg.bits,
        bank: reg.id.arch,
        role: match reg.id.role {
            RegisterRole::Physical => abi::REGISTER_ROLE_PHYSICAL,
            RegisterRole::Flag => abi::REGISTER_ROLE_FLAG,
            RegisterRole::System => abi::REGISTER_ROLE_SYSTEM,
            RegisterRole::ProgramCounter => abi::REGISTER_ROLE_PROGRAM_COUNTER,
            _ => abi::REGISTER_ROLE_OTHER,
        },
        reserved: [0; 6],
        name: strings.intern(&namer(reg)),
    }
}

fn memory(request: &MemoryAccessRequest, strings: &mut Strings) -> abi::Memory {
    let (space, vendor_space) = match request.address_space {
        AddrSpace::Data => (abi::ADDRESS_SPACE_DATA, 0),
        AddrSpace::Code => (abi::ADDRESS_SPACE_CODE, 0),
        AddrSpace::Io => (abi::ADDRESS_SPACE_IO, 0),
        AddrSpace::Vendor(id) => (abi::ADDRESS_SPACE_VENDOR, id),
        #[allow(unreachable_patterns)]
        _ => (abi::ADDRESS_SPACE_OTHER, 0),
    };
    abi::Memory {
        address_bits: request.address_width_bits,
        data_bits: request.data_width_bits,
        vendor_space,
        space,
        may_fault: match request.may_fault {
            MayFaultPolicy::Never => abi::MAY_FAULT_NEVER,
            MayFaultPolicy::MayFault => abi::MAY_FAULT_MAY,
            MayFaultPolicy::MustFault => abi::MAY_FAULT_MUST,
            #[allow(unreachable_patterns)]
            _ => abi::MAY_FAULT_UNKNOWN,
        },
        endian: match request.endian {
            MemoryEndian::Little => abi::ENDIAN_LITTLE,
            MemoryEndian::Big => abi::ENDIAN_BIG,
            MemoryEndian::Unknown => abi::ENDIAN_UNKNOWN,
            #[allow(unreachable_patterns)]
            _ => abi::ENDIAN_OTHER,
        },
        privilege: match request.privilege {
            architectura_core::MemoryPrivilegePolicy::Current => abi::MEMORY_PRIVILEGE_CURRENT,
            architectura_core::MemoryPrivilegePolicy::Unprivileged => {
                abi::MEMORY_PRIVILEGE_UNPRIVILEGED
            }
            architectura_core::MemoryPrivilegePolicy::Unknown => abi::MEMORY_PRIVILEGE_UNKNOWN,
            _ => abi::MEMORY_PRIVILEGE_OTHER,
        },
        reserved: [0; 6],
        detail: strings.intern(&format!("{request:?}")),
    }
}

pub(crate) fn binop_code(op: BinOp) -> u32 {
    match op {
        BinOp::Add => abi::BINOP_ADD,
        BinOp::Sub => abi::BINOP_SUB,
        BinOp::Mul => abi::BINOP_MUL,
        BinOp::UDiv => abi::BINOP_UDIV,
        BinOp::SDiv => abi::BINOP_SDIV,
        BinOp::URem => abi::BINOP_UREM,
        BinOp::SRem => abi::BINOP_SREM,
        BinOp::And => abi::BINOP_AND,
        BinOp::Or => abi::BINOP_OR,
        BinOp::Xor => abi::BINOP_XOR,
        BinOp::AndNot => abi::BINOP_AND_NOT,
        BinOp::OrNot => abi::BINOP_OR_NOT,
        BinOp::Xnor => abi::BINOP_XNOR,
        BinOp::Shl => abi::BINOP_SHL,
        BinOp::LShr => abi::BINOP_LSHR,
        BinOp::AShr => abi::BINOP_ASHR,
        BinOp::Rol => abi::BINOP_ROL,
        BinOp::Ror => abi::BINOP_ROR,
        BinOp::SMin => abi::BINOP_SMIN,
        BinOp::SMax => abi::BINOP_SMAX,
        BinOp::UMin => abi::BINOP_UMIN,
        BinOp::UMax => abi::BINOP_UMAX,
        BinOp::AddSatS => abi::BINOP_ADD_SAT_S,
        BinOp::AddSatU => abi::BINOP_ADD_SAT_U,
        BinOp::SubSatS => abi::BINOP_SUB_SAT_S,
        BinOp::SubSatU => abi::BINOP_SUB_SAT_U,
        BinOp::MulWideU => abi::BINOP_MUL_WIDE_U,
        BinOp::MulWideS => abi::BINOP_MUL_WIDE_S,
        _ => abi::OP_UNKNOWN,
    }
}

pub(crate) fn unop_code(op: UnOp) -> u32 {
    match op {
        UnOp::Not => abi::UNOP_NOT,
        UnOp::Neg => abi::UNOP_NEG,
        UnOp::Popcnt => abi::UNOP_POPCNT,
        UnOp::Clz => abi::UNOP_CLZ,
        UnOp::Ctz => abi::UNOP_CTZ,
        UnOp::Bswap => abi::UNOP_BSWAP,
        UnOp::BitReverse => abi::UNOP_BIT_REVERSE,
        _ => abi::OP_UNKNOWN,
    }
}

pub(crate) fn cmp_code(op: CmpOp) -> u32 {
    match op {
        CmpOp::Eq => abi::CMP_EQ,
        CmpOp::Ne => abi::CMP_NE,
        CmpOp::ULt => abi::CMP_ULT,
        CmpOp::ULe => abi::CMP_ULE,
        CmpOp::UGt => abi::CMP_UGT,
        CmpOp::UGe => abi::CMP_UGE,
        CmpOp::SLt => abi::CMP_SLT,
        CmpOp::SLe => abi::CMP_SLE,
        CmpOp::SGt => abi::CMP_SGT,
        CmpOp::SGe => abi::CMP_SGE,
        _ => abi::OP_UNKNOWN,
    }
}

fn fp_unary_name(
    kind: architectura::ir::FpUnaryKind,
    round: Option<architectura_core::RoundMode>,
) -> String {
    use architectura::ir::FpUnaryKind;
    use architectura_core::{FpUnOp, RoundMode};
    let (name, default) = match kind {
        FpUnaryKind::Unary(op) => (
            match op {
                FpUnOp::Sqrt => "fp.sqrt",
                FpUnOp::Neg => "fp.neg",
                FpUnOp::Abs => "fp.abs",
                FpUnOp::Round(_) => "fp.round",
                FpUnOp::Sin => "fp.sin",
                FpUnOp::Cos => "fp.cos",
                FpUnOp::Tan => "fp.tan",
                FpUnOp::Exp2M1 => "fp.exp2m1",
                _ => "fp.unknown",
            },
            match op {
                FpUnOp::Round(mode) => mode,
                _ => RoundMode::Dynamic,
            },
        ),
        FpUnaryKind::Convert => ("fp.convert", RoundMode::Dynamic),
        FpUnaryKind::ToInteger { signed } => (
            if signed { "fp.to_sint" } else { "fp.to_uint" },
            RoundMode::Dynamic,
        ),
        FpUnaryKind::FromInteger { signed } => (
            if signed { "sint.to_fp" } else { "uint.to_fp" },
            RoundMode::Dynamic,
        ),
    };
    let suffix = match round.unwrap_or(default) {
        RoundMode::Dynamic => "",
        RoundMode::Nearest => ".rne",
        RoundMode::NearestAway => ".rna",
        RoundMode::Zero => ".rtz",
        RoundMode::Up => ".rtp",
        RoundMode::Down => ".rtn",
        RoundMode::Odd => ".rto",
        _ => ".unknown",
    };
    format!("{name}{suffix}")
}

pub(crate) fn fpop_code(op: FpOp) -> u32 {
    match op {
        FpOp::Add => abi::FPOP_ADD,
        FpOp::Sub => abi::FPOP_SUB,
        FpOp::Mul => abi::FPOP_MUL,
        FpOp::Div => abi::FPOP_DIV,
        FpOp::Min => abi::FPOP_MIN,
        FpOp::Max => abi::FPOP_MAX,
        FpOp::Rem => abi::FPOP_REM,
        FpOp::MulX => abi::FPOP_MULX,
        FpOp::MinNm => abi::FPOP_MIN_NM,
        FpOp::MaxNm => abi::FPOP_MAX_NM,
        FpOp::Fma => abi::FPOP_FMA,
        _ => abi::OP_UNKNOWN,
    }
}

fn atomic_code(op: AtomicOp) -> u32 {
    match op {
        AtomicOp::Add => abi::ATOMIC_ADD,
        AtomicOp::Sub => abi::ATOMIC_SUB,
        AtomicOp::And => abi::ATOMIC_AND,
        AtomicOp::Or => abi::ATOMIC_OR,
        AtomicOp::Xor => abi::ATOMIC_XOR,
        AtomicOp::Xchg => abi::ATOMIC_XCHG,
        AtomicOp::Neg => abi::ATOMIC_NEG,
        AtomicOp::Not => abi::ATOMIC_NOT,
        AtomicOp::Min => abi::ATOMIC_MIN,
        AtomicOp::Max => abi::ATOMIC_MAX,
        AtomicOp::Clr => abi::ATOMIC_CLR,
        AtomicOp::SMax => abi::ATOMIC_SMAX,
        AtomicOp::SMin => abi::ATOMIC_SMIN,
        AtomicOp::UMax => abi::ATOMIC_UMAX,
        AtomicOp::UMin => abi::ATOMIC_UMIN,
        _ => abi::OP_UNKNOWN,
    }
}

// ─── instruction-terminal control ────────────────────────────────────────

pub(crate) fn control_kind<V, T, C, R>(
    control: &architectura_core::ControlTransfer<V, T, C, R>,
) -> u32 {
    match control.kind() {
        ControlTransferKind::Fallthrough => abi::CONTROL_FALLTHROUGH,
        ControlTransferKind::Jump => abi::CONTROL_JUMP,
        ControlTransferKind::Branch => abi::CONTROL_BRANCH,
        ControlTransferKind::Switch => abi::CONTROL_SWITCH,
        ControlTransferKind::Call => abi::CONTROL_CALL,
        ControlTransferKind::Return => abi::CONTROL_RETURN,
        ControlTransferKind::Trap => abi::CONTROL_TRAP,
        ControlTransferKind::ConditionalTrap => abi::CONTROL_CONDITIONAL_TRAP,
        ControlTransferKind::Stop => abi::CONTROL_STOP,
        ControlTransferKind::Repeat => abi::CONTROL_REPEAT,
        ControlTransferKind::LoopLatch => abi::CONTROL_LOOP_LATCH,
        #[allow(unreachable_patterns)]
        _ => abi::CONTROL_OTHER,
    }
}

fn flatten_control(
    control: &SemanticControl<ValueId>,
    next_address: Option<u64>,
    strings: &mut Strings,
) -> (abi::Control, Box<[abi::Successor]>) {
    let kind = control_kind(control);
    let mut condition = NO_VALUE;
    let mut successors = Vec::new();
    let mut detail = None;
    match control.inner() {
        ControlTransferInner::Edges(edges) => {
            for successor in edges.successors() {
                successors.push(flatten_successor(successor, next_address, strings));
            }
        }
        ControlTransferInner::Call(call) => {
            successors.push(flatten_successor(call.target(), next_address, strings));
            if let Some(continuation) = call.continuation() {
                let mut ret =
                    successor_record(abi::ROLE_RETURN_TARGET, 0, abi::GUARD_ALWAYS, NO_VALUE, 0);
                set_target(&mut ret, continuation.target(), next_address);
                successors.push(ret);
            }
            detail = Some(format!("{:?}", call.link()));
        }
        ControlTransferInner::Repeat(repeat) => {
            condition = value(*repeat.condition());
            successors.push(flatten_successor(repeat.exit(), next_address, strings));
            detail = Some(format!("repeat body {:?}", repeat.body()));
        }
        other => detail = Some(format!("{other:?}")),
    }
    let successors = successors.into_boxed_slice();
    let control = abi::Control {
        kind,
        condition,
        successors: slice_ptr(&successors),
        successor_count: count(successors.len()),
        reserved: 0,
        detail: detail.map_or(ptr::null(), |detail| strings.intern(&detail)),
    };
    (control, successors)
}

fn successor_record(
    role: u32,
    case_index: u32,
    guard: u32,
    guard_value: ValueIndex,
    case_value: u64,
) -> abi::Successor {
    abi::Successor {
        role,
        case_index,
        guard,
        guard_value,
        case_value,
        destination: abi::DEST_OTHER,
        target_value: NO_VALUE,
        address: 0,
        detail: ptr::null(),
    }
}

fn set_target(record: &mut abi::Successor, target: &ControlTarget<ValueId>, next: Option<u64>) {
    match target {
        ControlTarget::NextInstruction => {
            record.destination = abi::DEST_NEXT_INSTRUCTION;
            record.address = next.unwrap_or(0);
        }
        ControlTarget::Direct(address) => {
            record.destination = abi::DEST_DIRECT;
            record.address = *address;
        }
        ControlTarget::Indirect(target) => {
            record.destination = abi::DEST_INDIRECT;
            record.target_value = value(*target);
        }
        _ => record.destination = abi::DEST_OTHER,
    }
}

fn flatten_successor(
    successor: &ControlSuccessor<ValueId, ControlTarget<ValueId>, DecodeTransitionIntent>,
    next_address: Option<u64>,
    strings: &mut Strings,
) -> abi::Successor {
    let (role, case_index) = match successor.role() {
        ControlSuccessorRole::Fallthrough => (abi::ROLE_FALLTHROUGH, 0),
        ControlSuccessorRole::Transfer => (abi::ROLE_TRANSFER, 0),
        ControlSuccessorRole::Taken => (abi::ROLE_TAKEN, 0),
        ControlSuccessorRole::NotTaken => (abi::ROLE_NOT_TAKEN, 0),
        ControlSuccessorRole::Case(index) => (abi::ROLE_CASE, index),
        ControlSuccessorRole::Default => (abi::ROLE_DEFAULT, 0),
        ControlSuccessorRole::CallTarget => (abi::ROLE_CALL_TARGET, 0),
        ControlSuccessorRole::ReturnTarget => (abi::ROLE_RETURN_TARGET, 0),
        ControlSuccessorRole::RepeatExit => (abi::ROLE_REPEAT_EXIT, 0),
        #[allow(unreachable_patterns)]
        _ => (abi::ROLE_OTHER, 0),
    };
    let (guard, guard_value, case_value) = match successor.guard() {
        ControlGuard::Always => (abi::GUARD_ALWAYS, NO_VALUE, 0),
        ControlGuard::When(cond) => (abi::GUARD_WHEN, value(*cond), 0),
        ControlGuard::Unless(cond) => (abi::GUARD_UNLESS, value(*cond), 0),
        ControlGuard::SelectorEquals {
            selector,
            value: case,
        } => (
            abi::GUARD_SELECTOR_EQUALS,
            value(*selector),
            case.limbs().first().copied().unwrap_or(0),
        ),
        ControlGuard::SelectorDefault { selector } => {
            (abi::GUARD_SELECTOR_DEFAULT, value(*selector), 0)
        }
        #[allow(unreachable_patterns)]
        _ => (abi::GUARD_OTHER, NO_VALUE, 0),
    };
    let mut record = successor_record(role, case_index, guard, guard_value, case_value);
    match successor.destination() {
        ControlDestination::Target(target) => set_target(&mut record, target, next_address),
        ControlDestination::Trap(trap) => {
            record.destination = abi::DEST_TRAP;
            record.detail = strings.intern(trap.kind().name);
        }
        ControlDestination::Stop(stop) => {
            record.destination = abi::DEST_STOP;
            record.detail = strings.intern(&format!("{:?}", stop.reason()));
        }
        ControlDestination::Incomplete(unresolved) => {
            record.destination = abi::DEST_INCOMPLETE;
            record.detail = strings.intern(&format!("{:?}", unresolved.reason()));
        }
        #[allow(unreachable_patterns)]
        _ => {}
    }
    record
}

// ─── text rendering ──────────────────────────────────────────────────────

fn render_fragment(view: &FragmentView) -> String {
    let mut out = String::new();
    let info = &view.info;
    // SAFETY: both fields point at interned strings owned by `view`.
    let (mnemonic, disassembly) = unsafe {
        (
            std::ffi::CStr::from_ptr(info.mnemonic).to_string_lossy(),
            std::ffi::CStr::from_ptr(info.disassembly).to_string_lossy(),
        )
    };
    if info.has_address != 0 {
        let _ = write!(out, "{:#x}: ", info.address);
    }
    let heading = if disassembly.is_empty() {
        mnemonic.to_string()
    } else {
        disassembly.to_string()
    };
    let _ = writeln!(out, "{heading}");

    let bits = view.value_bits();
    let v = |id: ValueIndex| format!("v{id}");
    for (node, raw) in view.nodes.iter().zip(&view.fragment.nodes) {
        let outputs: Vec<_> = raw.outputs().iter().map(|id| id.0).collect();
        let inputs: Vec<_> = raw.inputs().iter().map(|id| v(id.0)).collect();
        let lhs = outputs
            .iter()
            .map(|&id| format!("{}:{}", v(id), bits.get(id as usize).copied().unwrap_or(0)))
            .collect::<Vec<_>>()
            .join(", ");
        let op_name = if node.op_name.is_null() {
            String::new()
        } else {
            // SAFETY: interned by this view.
            unsafe { std::ffi::CStr::from_ptr(node.op_name) }
                .to_string_lossy()
                .to_lowercase()
        };
        let mem = |node: &abi::Node| format!("mem{}", node.memory.data_bits);
        let rhs = match raw {
            Node::Const { value, .. } => format!("{value:#x}"),
            Node::WideConst { limbs, .. } => {
                let mut text = String::from("0x");
                for limb in limbs.iter().rev() {
                    let _ = write!(text, "{limb:016x}");
                }
                text
            }
            Node::OpaqueValue { .. } => "opaque".into(),
            Node::Choice { .. } => "choice".into(),
            Node::ReadReg { .. } => format!("read {}", view.register_text(&node.reg)),
            Node::WriteRegCond { .. } => format!(
                "write {} <- {} if {}",
                view.register_text(&node.reg),
                inputs[0],
                inputs[1]
            ),
            Node::WriteReg { .. } => format!(
                "write {} <- {}",
                view.register_text(&node.reg),
                inputs.join(", ")
            ),
            Node::LoadTry { .. } => format!("load.try.{} [{}]", mem(node), inputs.join(", ")),
            Node::Load { .. } | Node::LoadCond { .. } | Node::LoadExcl { .. } => {
                format!("load.{} [{}]", mem(node), inputs.join(", "))
            }
            Node::Store { .. } | Node::StoreCond { .. } | Node::StoreExcl { .. } => {
                format!("store.{} [{}]", mem(node), inputs.join(", "))
            }
            Node::ProbeWrite { .. } => {
                format!("probe.write.{} [{}]", mem(node), inputs.join(", "))
            }
            Node::ExtractElement { lane, .. } => format!("extract {}[{lane}]", inputs.join(", ")),
            Node::InsertElement { lane, .. } => format!("insert[{lane}] {}", inputs.join(", ")),
            Node::Select { .. } => format!("select {}", inputs.join(", ")),
            Node::Intrinsic { .. } | Node::IntrinsicMulti { .. } => {
                format!("intrinsic {op_name}({})", inputs.join(", "))
            }
            Node::AtomicRmw { .. } => {
                format!("atomic.{op_name}.{} {}", mem(node), inputs.join(", "))
            }
            Node::AtomicCmpxchg { .. } => format!("cmpxchg.{} {}", mem(node), inputs.join(", ")),
            Node::Fence { request } => format!("fence {request:?}"),
            Node::ClearReservation { reservation } => {
                format!("clear local reservation {}", reservation.0)
            }
            Node::Commit => "commit".into(),
            Node::Fault { kind } => format!("fault {}", kind.name),
            Node::TrapIf {
                cond,
                kind,
                error_code,
            } => match error_code {
                Some(code) => format!(
                    "trap_if {} {} error_code {}",
                    v(cond.0),
                    kind.name,
                    v(code.0)
                ),
                None => format!("trap_if {} {}", v(cond.0), kind.name),
            },
            Node::Require { pred, reason } => format!("require {} {reason}", v(pred.0)),
            Node::IndexedRegisterRead { .. } => {
                format!(
                    "indexed_read {}[{}]",
                    view.register_text(&node.reg),
                    inputs.join(", ")
                )
            }
            Node::IndexedRegisterWrite { .. } => {
                format!(
                    "indexed_write {}[..] {}",
                    view.register_text(&node.reg),
                    inputs.join(", ")
                )
            }
            Node::BinOp { .. }
            | Node::UnOp { .. }
            | Node::Compare { .. }
            | Node::Convert { .. }
            | Node::FpUnary { .. }
            | Node::FpCompare { .. }
            | Node::FpBinOpStatus { .. }
            | Node::FpBinOp { .. }
            | Node::FpFma { .. }
            | Node::FpFmaStatus { .. } => {
                let prefix = if matches!(raw, Node::FpBinOp { .. }) {
                    "f"
                } else {
                    ""
                };
                format!("{prefix}{op_name} {}", inputs.join(", "))
            }
        };
        if lhs.is_empty() {
            let _ = writeln!(out, "  {rhs}");
        } else {
            let _ = writeln!(out, "  {lhs} = {rhs}");
        }
    }

    let control = &view.control;
    let kind = match control.kind {
        abi::CONTROL_FALLTHROUGH => "fallthrough",
        abi::CONTROL_JUMP => "jump",
        abi::CONTROL_BRANCH => "branch",
        abi::CONTROL_SWITCH => "switch",
        abi::CONTROL_CALL => "call",
        abi::CONTROL_RETURN => "return",
        abi::CONTROL_TRAP => "trap",
        abi::CONTROL_CONDITIONAL_TRAP => "conditional_trap",
        abi::CONTROL_STOP => "stop",
        abi::CONTROL_REPEAT => "repeat",
        abi::CONTROL_LOOP_LATCH => "loop_latch",
        _ => "other",
    };
    let mut parts = Vec::new();
    for successor in view.successors.iter() {
        let guard = match successor.guard {
            abi::GUARD_WHEN => format!("if {} ", v(successor.guard_value)),
            abi::GUARD_UNLESS => format!("unless {} ", v(successor.guard_value)),
            abi::GUARD_SELECTOR_EQUALS => format!(
                "if {} == {:#x} ",
                v(successor.guard_value),
                successor.case_value
            ),
            _ => String::new(),
        };
        let target = match successor.destination {
            abi::DEST_NEXT_INSTRUCTION | abi::DEST_DIRECT => format!("{:#x}", successor.address),
            abi::DEST_INDIRECT => format!("[{}]", v(successor.target_value)),
            abi::DEST_TRAP => "trap".into(),
            abi::DEST_STOP => "stop".into(),
            abi::DEST_INCOMPLETE => "unresolved".into(),
            _ => "?".into(),
        };
        parts.push(format!("{guard}{target}"));
    }
    let _ = writeln!(out, "  -> {kind} {}", parts.join(" ; ").trim_end());
    out
}

// ─── functions ───────────────────────────────────────────────────────────

pub struct FunctionView {
    /// The lifted function and its architecture, for analyses that consume
    /// the whole function (symbolic execution).
    #[allow(dead_code)]
    pub(crate) source: (Function, &'static architectura_core::ArchManifest),
    #[allow(dead_code)]
    pub(crate) namer: Namer,
    #[allow(dead_code)]
    pub(crate) isa: Option<crate::lift::Isa>,
    /// Instruction facts by address, to rebuild an optimized copy.
    pub(crate) meta: std::collections::BTreeMap<u64, InsnMeta>,
    complete: bool,
    entry: u32,
    blocks: Box<[abi::Block]>,
    // Boxed so block records can point at fragments while this vector grows.
    #[allow(clippy::vec_box)]
    _fragments: Vec<Box<FragmentView>>,
    _fragment_ptrs: Vec<Box<[*const FragmentView]>>,
    _targets: Vec<Box<[abi::CfgTarget]>>,
    _cases: Vec<Box<[u64]>>,
    _edges: Vec<Box<[abi::ExceptionalEdge]>>,
    _strings: Strings,
}

impl FunctionView {
    pub(crate) fn new(lifted: LiftedFunction) -> Self {
        let LiftedFunction {
            namer,
            manifest,
            isa,
            function,
            meta,
        } = lifted;
        let mut strings = Strings::default();
        let mut fragments = Vec::new();
        let mut fragment_ptrs = Vec::new();
        let mut targets = Vec::new();
        let mut cases = Vec::new();
        let mut edges = Vec::new();
        let mut blocks = Vec::with_capacity(function.blocks().len());
        let platform = Platform::of_manifest(manifest);

        for block in function.blocks().values() {
            let BasicBlock {
                id,
                start_address,
                fragments: block_fragments,
                terminator,
                exceptional_edges,
                ..
            } = block;
            let ptrs = block_fragments
                .iter()
                .map(|fragment| {
                    let address = fragment.source_address;
                    let insn = address.and_then(|address| meta.get(&address));
                    let view = Box::new(FragmentView::build(
                        namer,
                        platform,
                        fragment.clone(),
                        address,
                        insn,
                    ));
                    let pointer: *const FragmentView = &*view;
                    fragments.push(view);
                    pointer
                })
                .collect::<Box<[_]>>();
            let terminator = flatten_terminator(terminator, &mut targets, &mut cases, &mut strings);
            let block_edges = exceptional_edges
                .iter()
                .map(|edge| abi::ExceptionalEdge {
                    target_block: edge.target.0,
                    reserved: 0,
                    detail: strings.intern(&format!("{edge:?}")),
                })
                .collect::<Box<[_]>>();
            blocks.push(abi::Block {
                id: id.0,
                fragment_count: count(ptrs.len()),
                start_address: *start_address,
                fragments: slice_ptr(&ptrs),
                terminator,
                exceptional_edges: slice_ptr(&block_edges),
                exceptional_edge_count: count(block_edges.len()),
                reserved: 0,
            });
            fragment_ptrs.push(ptrs);
            edges.push(block_edges);
        }

        Self {
            complete: function.completion() == Completion::Complete,
            entry: function.entry().0,
            source: (function, manifest),
            namer,
            isa,
            meta,
            blocks: blocks.into_boxed_slice(),
            _fragments: fragments,
            _fragment_ptrs: fragment_ptrs,
            _targets: targets,
            _cases: cases,
            _edges: edges,
            _strings: strings,
        }
    }

    pub fn complete(&self) -> bool {
        self.complete
    }

    pub fn entry(&self) -> u32 {
        self.entry
    }

    pub fn blocks(&self) -> &[abi::Block] {
        &self.blocks
    }

    /// A view of `function` with the same platform and instruction facts.
    pub(crate) fn rebuild(&self, function: Function) -> Self {
        Self::new(LiftedFunction {
            namer: self.namer,
            manifest: self.source.1,
            isa: self.isa,
            function,
            meta: self.meta.clone(),
        })
    }
}

fn block_value(value: Option<&architectura::ir::BlockValue>) -> abi::BlockValue {
    value.map_or(abi::BlockValue::NONE, |value| abi::BlockValue {
        fragment: count(value.fragment),
        value: value.value.0,
    })
}

fn cfg_target(target: &CfgTarget) -> abi::CfgTarget {
    match target {
        CfgTarget::Block { block, .. } => abi::CfgTarget {
            kind: abi::TARGET_BLOCK,
            block: block.0,
            address: 0,
            value: abi::BlockValue::NONE,
        },
        CfgTarget::Direct { va, .. } => abi::CfgTarget {
            kind: abi::TARGET_DIRECT,
            block: u32::MAX,
            address: *va,
            value: abi::BlockValue::NONE,
        },
        CfgTarget::Indirect { value, .. } => abi::CfgTarget {
            kind: abi::TARGET_INDIRECT,
            block: u32::MAX,
            address: 0,
            value: block_value(value.as_ref()),
        },
    }
}

fn flatten_terminator(
    terminator: &Terminator,
    targets_storage: &mut Vec<Box<[abi::CfgTarget]>>,
    cases_storage: &mut Vec<Box<[u64]>>,
    strings: &mut Strings,
) -> abi::Terminator {
    let mut condition = abi::BlockValue::NONE;
    let mut targets = Vec::new();
    let mut cases = Vec::new();
    let mut detail = None;
    let kind = match terminator {
        Terminator::Jump(target) => {
            targets.push(cfg_target(target));
            abi::TERM_JUMP
        }
        Terminator::Branch {
            condition: cond,
            taken,
            fallthrough,
        } => {
            condition = block_value(cond.as_ref());
            targets.push(cfg_target(taken));
            targets.push(cfg_target(fallthrough));
            abi::TERM_BRANCH
        }
        Terminator::Switch {
            selector,
            cases: switch_cases,
            default,
        } => {
            condition = block_value(selector.as_ref());
            for (case, target) in switch_cases {
                cases.push(case.limbs().first().copied().unwrap_or(0));
                targets.push(cfg_target(target));
            }
            targets.push(cfg_target(default));
            abi::TERM_SWITCH
        }
        Terminator::Call {
            target,
            continuation,
        } => {
            targets.push(cfg_target(target));
            targets.extend(continuation.iter().map(cfg_target));
            abi::TERM_CALL
        }
        Terminator::Return { target } => {
            condition = block_value(target.as_ref());
            abi::TERM_RETURN
        }
        Terminator::Trap { trap } => {
            detail = Some(trap.kind().name.to_string());
            abi::TERM_TRAP
        }
        Terminator::ConditionalTrap {
            condition: cond,
            trap,
            fallthrough,
        } => {
            condition = block_value(Some(cond));
            targets.push(cfg_target(fallthrough));
            detail = Some(trap.kind().name.to_string());
            abi::TERM_CONDITIONAL_TRAP
        }
        Terminator::Stop { reason } => {
            detail = Some(format!("{reason:?}"));
            abi::TERM_STOP
        }
        Terminator::Repeat { continuation } => {
            targets.push(cfg_target(continuation));
            abi::TERM_REPEAT
        }
        Terminator::Unreachable => abi::TERM_UNREACHABLE,
        #[allow(unreachable_patterns)]
        other => {
            detail = Some(format!("{other:?}"));
            abi::TERM_OTHER
        }
    };
    let targets = targets.into_boxed_slice();
    let cases = cases.into_boxed_slice();
    let record = abi::Terminator {
        kind,
        target_count: count(targets.len()),
        targets: slice_ptr(&targets),
        condition,
        case_values: slice_ptr(&cases),
        detail: detail.map_or(ptr::null(), |detail| strings.intern(&detail)),
    };
    targets_storage.push(targets);
    cases_storage.push(cases);
    record
}

#[cfg(test)]
mod tests {
    use super::*;
    use architectura::ir::RtlEmitter;
    use architectura_core::{ControlEffect, IrEmitter};

    fn request(bits: u16) -> MemoryAccessRequest {
        MemoryAccessRequest::new(AddrSpace::Data, 64, bits, 8, MemoryEndian::Little)
    }

    fn inputs(node: &abi::Node) -> Vec<ValueIndex> {
        // SAFETY: the view owns `input_count` indices behind `inputs`.
        unsafe { std::slice::from_raw_parts(node.inputs, node.input_count as usize) }.to_vec()
    }

    #[test]
    fn probe_write_flattens_to_node_probe_write_with_operands_and_request() {
        let mut emitter = RtlEmitter::new();
        let addr = emitter.imm(0x1000, 64);
        let cond = emitter.imm(1, 1);
        emitter.probe_write(addr, None, request(32));
        emitter.probe_write(addr, Some(cond), request(16).conventional_guarded_store());
        let fragment = emitter.finish_legacy(ControlEffect::FallThrough);
        let view = FragmentView::build(|reg| format!("{reg:?}"), None, fragment, Some(0x40), None);

        let probes: Vec<_> = view
            .nodes()
            .iter()
            .filter(|node| node.kind == abi::NODE_PROBE_WRITE)
            .collect();
        assert_eq!(abi::NODE_PROBE_WRITE, 30);
        assert_eq!(probes.len(), 2);
        for probe in &probes {
            assert_eq!(probe.output_count, 0, "a write probe produces no value");
            assert_eq!(probe.memory.address_bits, 64);
            assert_eq!(probe.memory.space, abi::ADDRESS_SPACE_DATA);
            assert_eq!(probe.memory.endian, abi::ENDIAN_LITTLE);
            assert!(!probe.memory.detail.is_null());
        }
        assert_eq!(inputs(probes[0]), vec![addr.0]);
        assert_eq!(probes[0].memory.data_bits, 32);
        assert_eq!(inputs(probes[1]), vec![addr.0, cond.0]);
        assert_eq!(probes[1].memory.data_bits, 16);

        // SAFETY: `text` is a NUL-terminated string owned by `view`.
        let text = unsafe { std::ffi::CStr::from_ptr(view.text()) }
            .to_string_lossy()
            .into_owned();
        assert!(
            text.contains(&format!("probe.write.mem32 [v{}]", addr.0)),
            "{text}"
        );
        assert!(
            text.contains(&format!("probe.write.mem16 [v{}, v{}]", addr.0, cond.0)),
            "{text}"
        );
    }
}

#[cfg(test)]
mod guarded_register_tests {
    use super::*;
    use architectura::ir::RtlEmitter;
    use architectura_core::{ControlEffect, IrEmitter};

    #[test]
    fn clear_reservation_exports_appended_node_kind_and_exact_monitor_without_memory() {
        let mut emitter = RtlEmitter::new();
        emitter.clear_reservation(architectura_core::ReservationId(u32::MAX));
        let view = FragmentView::build(
            |_| "unused".to_string(),
            None,
            emitter.finish_legacy(ControlEffect::FallThrough),
            None,
            None,
        );
        let [node] = view.nodes() else {
            panic!("one monitor effect")
        };
        assert_eq!(node.kind, 32);
        assert_eq!(node.constant, u64::from(u32::MAX));
        assert_eq!(node.input_count, 0);
        assert_eq!(node.output_count, 0);
        assert_eq!(node.bits, 0);
        assert!(render_fragment(&view).contains("clear local reservation 4294967295"));
    }

    #[test]
    fn guarded_node_exports_value_then_one_bit_predicate_without_changing_layout() {
        let mut emitter = RtlEmitter::new();
        let reg = architectura::arm64::regmap::gpr(0, 64);
        let value = emitter.imm(7, 64);
        let predicate = emitter.imm(0, 1);
        emitter.write_reg_cond_with_policy(reg, value, predicate, RegisterWritePolicy::ZeroUpper);
        let view = FragmentView::build(
            |_| "x0".to_string(),
            None,
            emitter.finish_legacy(ControlEffect::FallThrough),
            None,
            None,
        );
        let node = view
            .nodes()
            .iter()
            .find(|node| node.kind == abi::NODE_WRITE_REG_COND)
            .unwrap();
        assert_eq!(node.kind, 31);
        assert_eq!(node.op, abi::WRITE_POLICY_ZERO_UPPER);
        assert_eq!(node.bits, 64);
        assert_eq!(node.reg.cid, reg.id.cid);
        assert_eq!(node.input_count, 2);
        assert_eq!(node.output_count, 0);
        assert!(render_fragment(&view).contains("write x0 <- v0 if v1"));
        // The view owns this two-element slice for the duration of the test.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(node.inputs, 2) },
            &[value.0, predicate.0]
        );
    }
}
