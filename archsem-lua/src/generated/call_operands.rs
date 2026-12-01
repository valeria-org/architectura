// @generated from semantics/lua/calls.asem; see archsem-lua/README.md.

pub(crate) struct Call {
    pub(crate) callable: u32,
    pub(crate) input: InputWindow,
    pub(crate) output: OutputWindow,
    pub(crate) prototype: usize,
    pub(crate) return_to: u64,
}
impl Call {
    pub(crate) fn operands(self) -> Vec<OperandView> {
        vec![
            OperandView::Register(LUA_FRAME),
            immediate(self.prototype as u64),
            slot(self.callable),
            slot(self.input.base),
            immediate(self.input.count.abi_count()),
            immediate(u64::from(self.input.count.uses_multres())),
            slot(self.output.base),
            immediate(self.output.count.abi_count()),
            immediate(self.return_to),
        ]
    }
}

pub(crate) struct IteratorCall {
    pub(crate) arg1: u32,
    pub(crate) arg2: u32,
    pub(crate) continuation: u64,
    pub(crate) control: u32,
    pub(crate) gap: u32,
    pub(crate) generator: u32,
    pub(crate) output: OutputWindow,
    pub(crate) prototype: usize,
    pub(crate) return_to: u64,
    pub(crate) state: u32,
}
impl IteratorCall {
    pub(crate) fn operands(self) -> Vec<OperandView> {
        vec![
            OperandView::Register(LUA_FRAME),
            immediate(self.prototype as u64),
            slot(self.generator),
            slot(self.state),
            slot(self.control),
            slot(self.output.base),
            slot(self.arg1),
            slot(self.arg2),
            slot(self.gap),
            immediate(self.output.count.abi_count()),
            immediate(self.return_to),
            immediate(self.continuation),
        ]
    }
}

pub(crate) struct Prepare {
    pub(crate) prototype: usize,
}
impl Prepare {
    pub(crate) fn operands(self) -> Vec<OperandView> {
        vec![
            OperandView::Register(LUA_FRAME),
            immediate(self.prototype as u64),
        ]
    }
}

pub(crate) struct Returning {
    pub(crate) close: bool,
    pub(crate) input: InputWindow,
    pub(crate) prototype: usize,
}
impl Returning {
    pub(crate) fn operands(self) -> Vec<OperandView> {
        vec![
            OperandView::Register(LUA_FRAME),
            immediate(self.prototype as u64),
            slot(self.input.base),
            immediate(self.input.count.abi_count()),
            immediate(u64::from(self.input.count.uses_multres())),
            immediate(u64::from(self.close)),
        ]
    }
}

#[cfg(feature = "runtime")]
pub(crate) struct SpecialIterator {
    pub(crate) body: u64,
    pub(crate) exit: u64,
    pub(crate) key: u32,
    pub(crate) pc: u64,
    pub(crate) prototype: usize,
    pub(crate) state: u32,
    pub(crate) value: u32,
}
#[cfg(feature = "runtime")]
impl SpecialIterator {
    pub(crate) fn operands(self) -> Vec<OperandView> {
        vec![
            OperandView::Register(LUA_FRAME),
            immediate(self.prototype as u64),
            immediate(self.pc),
            slot(self.state),
            slot(self.key),
            slot(self.value),
            immediate(self.body),
            immediate(self.exit),
        ]
    }
}

pub(crate) struct Tail {
    pub(crate) callable: u32,
    pub(crate) close: bool,
    pub(crate) early_close: bool,
    pub(crate) input: InputWindow,
    pub(crate) legacy_continuation: bool,
    pub(crate) prototype: usize,
    pub(crate) return_to: u64,
}
impl Tail {
    pub(crate) fn operands(self) -> Vec<OperandView> {
        vec![
            OperandView::Register(LUA_FRAME),
            immediate(self.prototype as u64),
            slot(self.callable),
            slot(self.input.base),
            immediate(self.input.count.abi_count()),
            immediate(u64::from(self.input.count.uses_multres())),
            immediate(u64::from(self.close)),
            immediate(self.return_to),
            immediate(u64::from(self.early_close)),
            immediate(u64::from(self.legacy_continuation)),
        ]
    }
}

pub(crate) struct Varargs {
    pub(crate) output: OutputWindow,
    pub(crate) prototype: usize,
}
impl Varargs {
    pub(crate) fn operands(self) -> Vec<OperandView> {
        vec![
            OperandView::Register(LUA_FRAME),
            immediate(self.prototype as u64),
            slot(self.output.base),
            immediate(self.output.count.abi_count()),
        ]
    }
}
