//! Caller-selected optimization: which passes run, what register DCE treats
//! as live where control leaves a function, and which fault boundaries
//! observe register state.
//!
//! An `archsem_optimize_options` record is copied into [`OptimizeSettings`]
//! when it is received, so the caller's register arrays need not outlive the
//! call. Exit roots that depend on the function (every register it touches
//! except the status flags) are resolved per function.

use std::collections::BTreeSet;

use architectura::ir::{
    register_view, CallMemoryEffect, CallSummary, Completion, ExceptionalStateRoots, ExitLiveness,
    ExitLivenessPolicy, ExitRoots, ExpressionForwardConfig, Fragment, Function,
    FunctionOptimizeConfig, FunctionOptimizePasses, MemoryObservationRoots, OptimizeConfig,
    ParentReg, RegisterDceConfig,
};
use architectura_core::{ArchManifest, RegisterDesc};

use crate::lift::Failure;
use crate::platform::Platform;
use crate::{abi, array, invalid};

/// The roots of one exit kind, before they are resolved against a function.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Roots {
    AllWritten,
    /// Each register roots its whole manifest-normalized parent.
    Explicit(Vec<RegisterDesc>),
    /// Each register roots exactly its own bits.
    Slices(Vec<RegisterDesc>),
    /// Every register the function references except the status flags.
    AllWrittenExceptStatusFlags,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CallSpec {
    inputs: Vec<RegisterDesc>,
    outputs: Vec<RegisterDesc>,
    /// Also every status flag among the outputs (the ABI preset).
    status_flag_outputs: bool,
    returns: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Liveness {
    Uniform(Roots),
    /// Indexed by `EXIT_KIND_*`.
    PerExit {
        roots: Box<[Roots; 7]>,
        calls: Option<CallSpec>,
    },
}

/// A parsed `archsem_optimize_options` record.
#[derive(Clone, Debug)]
pub(crate) struct OptimizeSettings {
    fragment_simplify: bool,
    fragment: OptimizeConfig,
    function_simplify: bool,
    fragment_local: bool,
    passes: FunctionOptimizePasses,
    max_iterations: usize,
    exceptional: ExceptionalStateRoots,
    liveness: Liveness,
    canonicalize_cfg: bool,
}

impl Default for OptimizeSettings {
    /// What `ARCHSEM_LIFTER_OPTIMIZE` selects: every pass, strict fault
    /// observation, and every referenced register live at every exit.
    fn default() -> Self {
        Self {
            fragment_simplify: true,
            fragment: OptimizeConfig::default(),
            function_simplify: true,
            fragment_local: true,
            passes: FunctionOptimizePasses::ALL,
            max_iterations: FunctionOptimizeConfig::strict().max_iterations,
            exceptional: ExceptionalStateRoots::strict(),
            liveness: Liveness::Uniform(Roots::AllWritten),
            canonicalize_cfg: false,
        }
    }
}

fn any_fragment_pass(config: &OptimizeConfig) -> bool {
    config.fold_constants
        || config.simplify_identities
        || config.eliminate_dead_pure
        || config.simplify_false_predicates
        || config.canonicalize_expressions
        || config.eliminate_common_subexpressions
}

impl OptimizeSettings {
    /// Parse a caller record. Register names (a record with `bits == 0` and a
    /// `name`) resolve against `platform`.
    ///
    /// # Safety
    ///
    /// Every array the record points at must hold its stated count of valid
    /// records, and every register name must be NUL-terminated.
    pub(crate) unsafe fn parse(
        record: &abi::OptimizeOptions,
        platform: Option<Platform>,
    ) -> Result<Self, Failure> {
        if record.flags & !abi::OPTIMIZE_KNOWN_FLAGS != 0 {
            return Err(invalid(&format!(
                "unknown optimize flags {:#x}",
                record.flags & !abi::OPTIMIZE_KNOWN_FLAGS
            )));
        }
        if record.disabled_fragment_passes & !abi::FRAGMENT_PASSES_ALL != 0 {
            return Err(invalid("unknown fragment pass bits"));
        }
        if record.disabled_function_passes & !abi::FUNCTION_PASSES_ALL != 0 {
            return Err(invalid("unknown function pass bits"));
        }
        let fragment_on = |bit: u32| record.disabled_fragment_passes & bit == 0;
        let function_on = |bit: u32| record.disabled_function_passes & bit == 0;
        let assume = |bit: u32| record.flags & bit != 0;
        let registers = |data: *const abi::Register, count: usize, what: &str| {
            // SAFETY: guaranteed by the caller.
            let records = unsafe { array(data, count, what) }?;
            records
                .iter()
                // SAFETY: guaranteed by the caller.
                .map(|reg| unsafe { register_desc(reg, platform) })
                .collect::<Result<Vec<_>, _>>()
        };
        let liveness = match record.exit_liveness {
            abi::EXIT_LIVENESS_ALL_WRITTEN => Liveness::Uniform(Roots::AllWritten),
            abi::EXIT_LIVENESS_EXPLICIT => Liveness::Uniform(Roots::Explicit(registers(
                record.live_registers,
                record.live_register_count,
                "live register array",
            )?)),
            abi::EXIT_LIVENESS_EXPLICIT_SLICES => Liveness::Uniform(Roots::Slices(registers(
                record.live_registers,
                record.live_register_count,
                "live register array",
            )?)),
            abi::EXIT_LIVENESS_PER_EXIT => {
                // SAFETY: guaranteed by the caller.
                let entries = unsafe {
                    array(
                        record.exit_roots,
                        record.exit_root_count,
                        "exit roots array",
                    )
                }?;
                if entries.len() > abi::EXIT_KIND_COUNT as usize {
                    return Err(invalid(&format!(
                        "exit_root_count {} exceeds the {} exit kinds",
                        entries.len(),
                        abi::EXIT_KIND_COUNT
                    )));
                }
                let mut roots: [Roots; 7] = std::array::from_fn(|_| Roots::AllWritten);
                for (slot, entry) in roots.iter_mut().zip(entries) {
                    let list =
                        || registers(entry.registers, entry.register_count, "exit root registers");
                    *slot = match entry.kind {
                        abi::EXIT_ROOTS_ALL_WRITTEN => Roots::AllWritten,
                        abi::EXIT_ROOTS_EXPLICIT => Roots::Explicit(list()?),
                        abi::EXIT_ROOTS_EXPLICIT_SLICES => Roots::Slices(list()?),
                        abi::EXIT_ROOTS_ALL_WRITTEN_EXCEPT_STATUS_FLAGS => {
                            Roots::AllWrittenExceptStatusFlags
                        }
                        other => return Err(invalid(&format!("unknown exit roots kind {other}"))),
                    };
                }
                // SAFETY: guaranteed by the caller.
                let calls = match unsafe { record.call_summary.as_ref() } {
                    None => None,
                    Some(summary) => {
                        if summary.flags & !abi::CALL_KNOWN_FLAGS != 0 {
                            return Err(invalid("unknown call summary flags"));
                        }
                        Some(CallSpec {
                            inputs: registers(
                                summary.inputs,
                                summary.input_count,
                                "call input array",
                            )?,
                            outputs: registers(
                                summary.outputs,
                                summary.output_count,
                                "call output array",
                            )?,
                            status_flag_outputs: false,
                            returns: summary.flags & abi::CALL_NO_RETURN == 0,
                        })
                    }
                };
                Liveness::PerExit {
                    roots: Box::new(roots),
                    calls,
                }
            }
            abi::EXIT_LIVENESS_ABI => {
                let mut roots: [Roots; 7] = std::array::from_fn(|_| Roots::AllWritten);
                roots[abi::EXIT_KIND_RETURN as usize] = Roots::AllWrittenExceptStatusFlags;
                roots[abi::EXIT_KIND_CALL as usize] = Roots::AllWrittenExceptStatusFlags;
                Liveness::PerExit {
                    roots: Box::new(roots),
                    calls: Some(CallSpec {
                        inputs: Vec::new(),
                        outputs: Vec::new(),
                        status_flag_outputs: true,
                        returns: true,
                    }),
                }
            }
            other => return Err(invalid(&format!("unknown exit liveness {other}"))),
        };
        Ok(Self {
            fragment_simplify: fragment_on(abi::FRAGMENT_PASS_TYPED_SIMPLIFY),
            fragment: OptimizeConfig {
                fold_constants: fragment_on(abi::FRAGMENT_PASS_FOLD_CONSTANTS),
                simplify_identities: fragment_on(abi::FRAGMENT_PASS_SIMPLIFY_IDENTITIES),
                eliminate_dead_pure: fragment_on(abi::FRAGMENT_PASS_ELIMINATE_DEAD_PURE),
                simplify_false_predicates: fragment_on(
                    abi::FRAGMENT_PASS_SIMPLIFY_FALSE_PREDICATES,
                ),
                canonicalize_expressions: fragment_on(abi::FRAGMENT_PASS_CANONICALIZE_EXPRESSIONS),
                eliminate_common_subexpressions: fragment_on(
                    abi::FRAGMENT_PASS_ELIMINATE_COMMON_SUBEXPRESSIONS,
                ),
            },
            function_simplify: function_on(abi::FUNCTION_PASS_TYPED_SIMPLIFY),
            fragment_local: function_on(abi::FUNCTION_PASS_FRAGMENT_LOCAL),
            passes: FunctionOptimizePasses {
                expression_forward: function_on(abi::FUNCTION_PASS_EXPRESSION_FORWARD),
                register_sccp: function_on(abi::FUNCTION_PASS_REGISTER_SCCP),
                constant_control_flow: function_on(abi::FUNCTION_PASS_CONSTANT_CONTROL_FLOW),
                register_dce: function_on(abi::FUNCTION_PASS_REGISTER_DCE),
            },
            max_iterations: if record.max_iterations == 0 {
                FunctionOptimizeConfig::strict().max_iterations
            } else {
                record.max_iterations as usize
            },
            exceptional: ExceptionalStateRoots {
                memory: if assume(abi::OPTIMIZE_ASSUME_MEMORY_FAULT_STATE_UNOBSERVED) {
                    MemoryObservationRoots::None
                } else {
                    MemoryObservationRoots::All
                },
                opaque_intrinsics: !assume(abi::OPTIMIZE_ASSUME_INTRINSIC_FAULT_STATE_UNOBSERVED),
                explicit_faults: !assume(abi::OPTIMIZE_ASSUME_EXPLICIT_FAULT_STATE_UNOBSERVED),
                terminal_traps: !assume(abi::OPTIMIZE_ASSUME_TRAP_STATE_UNOBSERVED),
            },
            liveness,
            canonicalize_cfg: assume(abi::OPTIMIZE_CANONICALIZE_CFG),
        })
    }

    /// Run the instruction-local passes over one fragment.
    pub(crate) fn optimize_fragment(&self, fragment: &mut Fragment) -> Result<(), Failure> {
        if self.fragment_simplify {
            architectura::simplify::simplify_fragment(fragment).map_err(lift_failed)?;
        }
        if any_fragment_pass(&self.fragment) {
            fragment.optimize(self.fragment).map_err(lift_failed)?;
        }
        Ok(())
    }

    /// Run the function pipeline over a complete function; an incomplete one
    /// is left as discovered.
    pub(crate) fn optimize_function(
        &self,
        arch: &ArchManifest,
        function: &mut Function,
    ) -> Result<(), Failure> {
        if function.completion() != Completion::Complete {
            return Ok(());
        }
        if self.function_simplify {
            architectura::simplify::simplify_function_unsummarized(function)
                .map_err(lift_failed)?;
        }
        if self.fragment_local && any_fragment_pass(&self.fragment) {
            function
                .optimize_fragments(self.fragment)
                .map_err(lift_failed)?;
        }
        let config = FunctionOptimizeConfig {
            register_dce: RegisterDceConfig {
                exit_liveness: self.exit_liveness(arch, function),
                exceptional_state: self.exceptional.clone(),
            },
            expression_forward: ExpressionForwardConfig {
                exceptional_state: self.exceptional.clone(),
            },
            max_iterations: self.max_iterations,
            passes: self.passes,
        };
        function
            .optimize_function(arch, &config)
            .map_err(lift_failed)?;
        if self.canonicalize_cfg {
            canonicalize(function)?;
        }
        Ok(())
    }

    /// The exit liveness these settings select for `function`.
    fn exit_liveness(&self, arch: &ArchManifest, function: &Function) -> ExitLiveness {
        let file = &arch.register_file;
        let parents = |registers: &[RegisterDesc]| -> BTreeSet<ParentReg> {
            registers
                .iter()
                .map(|&register| register_view(register, file).parent)
                .collect()
        };
        let status_flags: BTreeSet<ParentReg> = arch
            .flag_model
            .flags
            .iter()
            .map(|flag| register_view(flag.reg, file).parent)
            .collect();
        let resolve = |roots: &Roots| match roots {
            Roots::AllWritten => ExitRoots::AllWritten,
            Roots::Explicit(registers) => ExitRoots::Explicit(parents(registers)),
            Roots::Slices(registers) => ExitRoots::ExplicitSlices(registers.clone()),
            Roots::AllWrittenExceptStatusFlags => ExitRoots::Explicit(
                function
                    .referenced_parent_registers(arch)
                    .difference(&status_flags)
                    .copied()
                    .collect(),
            ),
        };
        match &self.liveness {
            Liveness::Uniform(Roots::AllWritten) => ExitLiveness::AllWritten,
            Liveness::Uniform(Roots::Slices(registers)) => {
                ExitLiveness::ExplicitSlices(registers.clone())
            }
            Liveness::Uniform(roots) => match resolve(roots) {
                ExitRoots::Explicit(parents) => ExitLiveness::Explicit(parents),
                _ => unreachable!("only explicit roots remain"),
            },
            Liveness::PerExit { roots, calls } => {
                let mut policy = ExitLivenessPolicy {
                    return_exit: resolve(&roots[abi::EXIT_KIND_RETURN as usize]),
                    call: resolve(&roots[abi::EXIT_KIND_CALL as usize]),
                    direct: resolve(&roots[abi::EXIT_KIND_DIRECT as usize]),
                    indirect: resolve(&roots[abi::EXIT_KIND_INDIRECT as usize]),
                    trap: resolve(&roots[abi::EXIT_KIND_TRAP as usize]),
                    stop: resolve(&roots[abi::EXIT_KIND_STOP as usize]),
                    repeat: resolve(&roots[abi::EXIT_KIND_REPEAT as usize]),
                    ..ExitLivenessPolicy::default()
                };
                policy.calls = calls.as_ref().map(|calls| {
                    let mut outputs = parents(&calls.outputs);
                    if calls.status_flag_outputs {
                        outputs.extend(status_flags.iter().copied());
                    }
                    CallSummary {
                        inputs: parents(&calls.inputs),
                        outputs,
                        // Register DCE does not consult the memory effect.
                        memory: CallMemoryEffect::Unknown,
                        returns: calls.returns,
                    }
                });
                ExitLiveness::PerExit(policy)
            }
        }
    }
}

/// Thread empty jumps and merge each block into its sole predecessor when
/// that predecessor jumps straight to it; an incomplete function is left as
/// discovered. The surviving blocks keep their ids.
pub(crate) fn canonicalize(function: &mut Function) -> Result<(), Failure> {
    if function.completion() != Completion::Complete {
        return Ok(());
    }
    function.canonicalize_cfg().map_err(lift_failed)?;
    Ok(())
}

fn lift_failed(error: impl std::fmt::Debug) -> Failure {
    Failure::new(abi::STATUS_LIFT_FAILED, format!("{error:?}"))
}

/// A caller register record: a structural identity, or (with `bits == 0`) a
/// name the platform resolves.
///
/// # Safety
///
/// A non-null `name` must be NUL-terminated.
pub(crate) unsafe fn register_desc(
    reg: &abi::Register,
    platform: Option<Platform>,
) -> Result<RegisterDesc, Failure> {
    if reg.bits == 0 && !reg.name.is_null() {
        // SAFETY: guaranteed by the caller.
        let name = unsafe { std::ffi::CStr::from_ptr(reg.name) }
            .to_str()
            .map_err(|_| invalid("register name is not UTF-8"))?;
        let platform =
            platform.ok_or_else(|| invalid("register names need a known architecture"))?;
        return platform
            .register_by_name(name)
            .map_err(|message| invalid(&message));
    }
    crate::machine_ffi::register_from_record(reg)
}
