//! An owned micro-op continuation for externally driven opaque services.
use super::*;

/// One opaque invocation, prepared after its inputs and preceding effects have
/// executed. Execute it once, then supply its outputs to the cursor. The caller
/// retains the emitter's normal fault/suppression and output-width contracts.
#[derive(Clone, Debug)]
pub struct OpaqueRequest<V> {
    pub descriptor: crate::OpaqueIntrinsic,
    pub arguments: SmallVec<[V; 4]>,
    pub site: crate::SemanticSite,
}

#[derive(Debug)]
pub enum CursorStep<V> {
    Opaque(OpaqueRequest<V>),
    Complete(SemanticControl<V>),
}

#[derive(Clone, Copy)]
struct Context {
    arch: crate::ArchManifest,
    mode: crate::CpuMode,
    profile: crate::ModeProfile,
    insn_va: u64,
    next_va: u64,
    binary_mode: crate::BinaryMode,
}

/// The enclosing-loop lanes of a work item ([`Env::outer_lanes`]).
type OuterLanes = SmallVec<[i64; 4]>;

enum Work<V> {
    Ops {
        ops: &'static [MicroOp],
        next: usize,
        path: SmallVec<[SemanticPathElement; 8]>,
        lane: i64,
        outer: OuterLanes,
    },
    /// `outer` is the body's enclosing-lane stack.
    Unroll {
        body: &'static [MicroOp],
        next: i64,
        count: i64,
        path: SmallVec<[SemanticPathElement; 8]>,
        outer: OuterLanes,
    },
    /// `outer` is the body's enclosing-lane stack.
    Vector {
        body: &'static [MicroOp],
        next: i64,
        max: i64,
        count: V,
        count_bits: u16,
        active: Slot,
        path: SmallVec<[SemanticPathElement; 8]>,
        outer: OuterLanes,
    },
}

/// Executes a verified static ASEM program up to each opaque operation, retaining
/// its value slots, structured-loop position and exact semantic provenance.
/// Resuming never replays earlier reads, writes, choices or calls.
///
/// The decoded instruction and architectural context are snapshotted at start.
/// `advance` must use the same logical emitter, image and architectural state;
/// their mutable execution state remains caller-owned between resumptions.
/// This cursor does not itself implement an external service, a scheduler,
/// coroutine roots or the service's own suspended continuation.
pub struct ProgramCursor<V: Clone> {
    context: Context,
    insn: ValidatedInsn,
    entry: crate::SemEntry,
    env: Env<V>,
    identity: SemanticProgramIdentityRef<'static>,
    work: Vec<Work<V>>,
    pending: Option<(&'static [Slot], u16)>,
    finished: bool,
}

fn protocol(detail: &'static str) -> LiftError {
    BackendCapabilityError::new("semantic VM continuation")
        .with_detail(detail)
        .into()
}

impl<V: Clone> ProgramCursor<V> {
    /// Performs the same complete preflight as `run_with_limits`, before any
    /// instruction effects, then starts a single instruction execution.
    pub fn new<E: IrEmitter<Value = V>>(
        program: &SemProgram,
        ctx: &mut LiftCtx<E>,
        insn: &dyn InsnView,
        entry: &crate::SemEntry,
        limits: &ResourceLimits,
    ) -> Result<Self, LiftError> {
        let (insn, entry) = prepare_program(program, ctx, insn, entry, limits)?;
        let entry = &entry;
        let mut env = initial_env(
            program.ops,
            program.n_slots,
            ctx.arch,
            &ctx.profile,
            &insn,
            entry,
            limits,
        );
        env.flag_demand = ctx.flag_demand();
        env.dead_ops = demand_dead_ops(program, ctx, &insn, &mut env);
        if ctx.segmentation_active() {
            env.written_operands = written_operands(program.ops, &insn, &env);
        }
        let identity = SemanticProgramIdentityRef::try_new(
            program.explicit_identity().unwrap_or(entry.mnemonic),
            program.revision(),
            limits,
        )
        .expect("verified program identity");
        ctx.emitter.set_semantic_site(None);
        ctx.emitter.set_terminal_semantic_site(None);
        ctx.emitter
            .set_compound_instruction(program.compound_instruction());
        start_memory_alignment(ctx, &insn, &mut StaticHooks, &mut env);
        Ok(Self {
            context: Context {
                arch: *ctx.arch,
                mode: ctx.mode,
                profile: ctx.profile,
                insn_va: ctx.insn_va,
                next_va: ctx.next_va,
                binary_mode: ctx.binary_mode,
            },
            insn,
            entry: *entry,
            env,
            identity,
            work: vec![Work::Ops {
                ops: program.ops,
                next: 0,
                path: SmallVec::new(),
                lane: 0,
                outer: SmallVec::new(),
            }],
            pending: None,
            finished: false,
        })
    }

    /// All retained values, including vector-loop counts and a written PC.
    /// Embeddings can inspect these while maintaining their own GC roots.
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.env
            .slots
            .iter()
            .flatten()
            .chain(self.env.pc_write.iter())
            .chain(self.work.iter().filter_map(|work| match work {
                Work::Vector { count, .. } => Some(count),
                _ => None,
            }))
    }

    /// Values read by the remaining work before their slots are overwritten.
    /// Pending opaque output slots replace their old values. The caller owns
    /// and roots the pending request's inputs separately. Static branches and
    /// remaining loop iterations are resolved without executing emitter effects.
    /// Leaf signatures are conservative for conditional operations; a written
    /// PC and future vector-loop counts are also retained.
    pub fn live_values(&self) -> impl Iterator<Item = &V> {
        let mut defined = vec![false; self.env.slots.len()];
        let mut live = vec![false; self.env.slots.len()];
        if let Some((outputs, _)) = self.pending {
            for &slot in outputs {
                defined[usize::from(slot)] = true;
            }
        }
        let mut env = self.env.clone();
        for work in self.work.iter().rev() {
            let continued = match work {
                Work::Ops {
                    ops,
                    next,
                    lane,
                    outer,
                    ..
                } => {
                    env.lane = *lane;
                    env.outer_lanes.clone_from(outer);
                    live_slot_uses(&ops[*next..], &self.insn, &mut env, &mut defined, &mut live)
                }
                Work::Unroll {
                    body,
                    next,
                    count,
                    outer,
                    ..
                } => {
                    let mut continued = true;
                    env.outer_lanes.clone_from(outer);
                    for lane in *next..*count {
                        env.lane = lane;
                        if !live_slot_uses(body, &self.insn, &mut env, &mut defined, &mut live) {
                            continued = false;
                            break;
                        }
                    }
                    continued
                }
                Work::Vector {
                    body,
                    next,
                    max,
                    active,
                    outer,
                    ..
                } => {
                    let mut continued = true;
                    env.outer_lanes.clone_from(outer);
                    for lane in *next..*max {
                        env.lane = lane;
                        defined[usize::from(*active)] = true;
                        if !live_slot_uses(body, &self.insn, &mut env, &mut defined, &mut live) {
                            continued = false;
                            break;
                        }
                    }
                    continued
                }
            };
            if !continued {
                break;
            }
        }
        self.env
            .slots
            .iter()
            .enumerate()
            .filter_map(move |(i, value)| live[i].then_some(value.as_ref()).flatten())
            .chain(self.env.pc_write.iter())
            .chain(self.work.iter().filter_map(|work| match work {
                Work::Vector {
                    count, next, max, ..
                } if next < max => Some(count),
                _ => None,
            }))
    }

    /// Complete the outstanding opaque operation. An incorrect output count
    /// leaves the cursor unchanged so the caller can supply the correct outputs.
    /// Values must honor the widths in the prepared descriptor, just as for
    /// `IrEmitter::opaque_intrinsic`.
    pub fn supply_opaque(&mut self, outputs: Vec<V>) -> Result<(), LiftError> {
        let Some((destinations, bits)) = self.pending else {
            return Err(protocol("no opaque operation is pending"));
        };
        if outputs.len() != destinations.len() {
            return Err(protocol(
                "opaque output count disagrees with the prepared operation",
            ));
        }
        self.pending = None;
        for (&slot, value) in destinations.iter().zip(outputs) {
            self.env.set(slot, value, bits);
        }
        Ok(())
    }

    /// Continue through ordinary micro-ops until an opaque invocation or terminal
    /// control. A pending request must be completed before advancing again.
    pub fn advance<E: IrEmitter<Value = V>>(
        &mut self,
        emitter: &mut E,
        image: Option<&dyn crate::ImageReader>,
        arch_state: &mut dyn crate::ArchState,
    ) -> Result<CursorStep<V>, LiftError> {
        if self.finished || self.pending.is_some() {
            return Err(protocol("cursor is complete or awaiting opaque outputs"));
        }
        let context = self.context;
        let mut ctx = LiftCtx {
            emitter,
            arch: &context.arch,
            mode: context.mode,
            profile: context.profile,
            insn_va: context.insn_va,
            next_va: context.next_va,
            image,
            binary_mode: context.binary_mode,
            arch_state,
        };
        while let Some(work) = self.work.pop() {
            let (ops, index, mut path, lane, outer) = match work {
                Work::Ops {
                    ops,
                    next,
                    path,
                    lane,
                    outer,
                } => {
                    if next == ops.len() {
                        continue;
                    }
                    self.work.push(Work::Ops {
                        ops,
                        next: next + 1,
                        path: path.clone(),
                        lane,
                        outer: outer.clone(),
                    });
                    (ops, next, path, lane, outer)
                }
                Work::Unroll {
                    body,
                    next,
                    count,
                    path,
                    outer,
                } => {
                    if next >= count {
                        continue;
                    }
                    self.work.push(Work::Unroll {
                        body,
                        next: next + 1,
                        count,
                        path: path.clone(),
                        outer: outer.clone(),
                    });
                    let mut child = path;
                    child.push(SemanticPathElement::UnrollIteration(next as u32));
                    self.work.push(Work::Ops {
                        ops: body,
                        next: 0,
                        path: child,
                        lane: next,
                        outer,
                    });
                    continue;
                }
                Work::Vector {
                    body,
                    next,
                    max,
                    count,
                    count_bits,
                    active,
                    path,
                    outer,
                } => {
                    if next >= max {
                        continue;
                    }
                    self.work.push(Work::Vector {
                        body,
                        next: next + 1,
                        max,
                        count: count.clone(),
                        count_bits,
                        active,
                        path: path.clone(),
                        outer: outer.clone(),
                    });
                    self.env.lane = next;
                    self.env.outer_lanes.clone_from(&outer);
                    install_site(
                        ctx.emitter,
                        self.identity,
                        &path,
                        None,
                        Some(next as u32),
                        None,
                        &self.env.limits,
                    );
                    let lane = ctx.emitter.imm(next as u64, count_bits);
                    let value = ctx.emitter.compare(CmpOp::ULt, lane, count);
                    self.env.set(active, value, 1);
                    let mut child = path;
                    child.push(SemanticPathElement::VLoopIteration(next as u32));
                    self.work.push(Work::Ops {
                        ops: body,
                        next: 0,
                        path: child,
                        lane: next,
                        outer,
                    });
                    continue;
                }
            };
            self.env.lane = lane;
            if self.env.outer_lanes != outer {
                self.env.outer_lanes.clone_from(&outer);
            }
            let op = &ops[index];
            if self.env.dead_ops.contains(&op_address(op)) {
                continue;
            }
            path.push(SemanticPathElement::Op(index as u32));
            match *op {
                MicroOp::StaticIf { pred, then, els } => {
                    let (body, boundary) = if build_pred(pred, &self.insn, &self.env) {
                        (then, SemanticPathElement::Then)
                    } else {
                        (els, SemanticPathElement::Else)
                    };
                    path.push(boundary);
                    self.work.push(Work::Ops {
                        ops: body,
                        next: 0,
                        path,
                        lane,
                        outer,
                    });
                }
                MicroOp::Unroll { count, body } => {
                    let mut body_outer = outer;
                    body_outer.push(lane);
                    self.work.push(Work::Unroll {
                        body,
                        next: 0,
                        count: resolve(count, &self.insn, &self.env),
                        path,
                        outer: body_outer,
                    });
                }
                MicroOp::VLoop {
                    count,
                    count_bits,
                    max,
                    active,
                    body,
                } => {
                    let mut body_outer = outer;
                    body_outer.push(lane);
                    self.work.push(Work::Vector {
                        body,
                        next: 0,
                        max: resolve(max, &self.insn, &self.env),
                        count: self.env.get(count),
                        count_bits,
                        active,
                        path,
                        outer: body_outer,
                    });
                }
                MicroOp::OpaqueIntrinsic {
                    dsts,
                    args,
                    w,
                    descriptor: template,
                } => {
                    let bits = width(w, &self.insn, &self.env);
                    let mut arguments: SmallVec<[_; 4]> =
                        args.iter().map(|&s| self.env.get(s)).collect();
                    let mut input_bits: SmallVec<[_; 4]> =
                        args.iter().map(|&s| self.env.bits(s)).collect();
                    let output_bits: SmallVec<[_; 4]> = dsts.iter().map(|_| bits).collect();
                    install_site(
                        ctx.emitter,
                        self.identity,
                        &path,
                        semantic_operand_site(*op),
                        semantic_lane(*op, &self.insn, &self.env, &path),
                        semantic_pc_derived_constant(*op, &self.insn, &self.env),
                        &self.env.limits,
                    );
                    let mut descriptor = template
                        .materialize_with_limits(&input_bits, &output_bits, &self.env.limits)
                        .expect("verified opaque descriptor");
                    if let Some(layout) = ctx.segmentation_layout() {
                        let (changed, owned) = segment_opaque_inputs(
                            &mut ctx,
                            &self.env,
                            args,
                            &mut arguments,
                            &mut input_bits,
                            &descriptor,
                            layout,
                        );
                        if changed {
                            descriptor = template
                                .materialize_with_limits(
                                    &input_bits,
                                    &output_bits,
                                    &self.env.limits,
                                )
                                .expect("verified opaque descriptor");
                        }
                        declare_boundary_segments(&mut descriptor, layout, &owned);
                    }
                    let site = SemanticSiteRef::try_new(
                        self.identity,
                        &path,
                        semantic_operand_site(*op),
                        semantic_lane(*op, &self.insn, &self.env, &path),
                        &self.env.limits,
                    )
                    .expect("verified semantic site");
                    self.pending = Some((dsts, bits));
                    return Ok(CursorStep::Opaque(OpaqueRequest {
                        descriptor,
                        arguments,
                        site: site.to_owned(),
                    }));
                }
                _ => {
                    path.pop();
                    let mut site = SemanticExecutionSite {
                        identity: self.identity,
                        path,
                    };
                    if let Some(effect) = exec_indexed(
                        &ops[index..index + 1],
                        &mut ctx,
                        &self.insn,
                        &self.entry,
                        &mut self.env,
                        &mut StaticHooks,
                        &mut site,
                        index,
                    ) {
                        return self.complete(effect, ctx.emitter);
                    }
                }
            }
        }
        self.env.lane = 0;
        let path = [SemanticPathElement::ImplicitTerminal];
        let site = install_terminal_site(ctx.emitter, self.identity, &path, &self.env.limits);
        let effect = finish(
            EffectSpec::FallThrough,
            &self.insn,
            &self.entry,
            &self.env,
            site,
        );
        self.complete(effect, ctx.emitter)
    }

    fn complete<E: IrEmitter<Value = V>>(
        &mut self,
        effect: VmControlEffect<'static, V>,
        emitter: &mut E,
    ) -> Result<CursorStep<V>, LiftError> {
        self.finished = true;
        self.work.clear();
        emitter.set_semantic_site(None);
        let control = into_static_effect(effect, self.entry.fidelity, &self.env.limits)?;
        if let Some(parent) = control.repeat().and_then(|r| r.body().parent_site.as_ref()) {
            emitter.arm_repeat_instruction_execution(parent.as_ref());
        }
        Ok(CursorStep::Complete(control))
    }
}

/// Forward read-before-definition analysis over the exact remaining static
/// execution path. Emit-time expressions depend on frozen instruction/entry
/// metadata and the loop lane, so slot values need no evaluation here.
fn live_slot_uses<V: Clone>(
    ops: &[MicroOp],
    insn: &dyn InsnView,
    env: &mut Env<V>,
    defined: &mut [bool],
    live: &mut [bool],
) -> bool {
    for op in ops {
        if env.dead_ops.contains(&op_address(op)) {
            continue;
        }
        match *op {
            MicroOp::StaticIf { pred, then, els } => {
                let body = if build_pred(pred, insn, env) {
                    then
                } else {
                    els
                };
                if !live_slot_uses(body, insn, env, defined, live) {
                    return false;
                }
            }
            MicroOp::Unroll { count, body }
            | MicroOp::VLoop {
                max: count, body, ..
            } => {
                let count = resolve(count, insn, env);
                let saved = env.enter_loop();
                if let MicroOp::VLoop { count, .. } = *op {
                    let i = usize::from(count);
                    live[i] |= !defined[i];
                }
                for lane in 0..count {
                    env.lane = lane;
                    if let MicroOp::VLoop { active, .. } = *op {
                        defined[usize::from(active)] = true;
                    }
                    if !live_slot_uses(body, insn, env, defined, live) {
                        env.exit_loop(saved);
                        return false;
                    }
                }
                env.exit_loop(saved);
            }
            _ => {
                let slots = leaf_slots(op, insn);
                for slot in slots.uses {
                    let i = usize::from(slot);
                    live[i] |= !defined[i];
                }
                for slot in slots.defs {
                    defined[usize::from(slot)] = true;
                }
                if matches!(op, MicroOp::Return(_)) {
                    return false;
                }
            }
        }
    }
    true
}
