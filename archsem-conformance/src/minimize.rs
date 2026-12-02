//! Bounded, deterministic minimization of oracle-disagreement inputs.
//!
//! A disagreement artifact is self-contained: its observations describe the
//! exact instruction and initial state stored beside them.  A reducer must not
//! mutate those inputs and retain stale observations.  This module therefore
//! passes an [`OracleDisagreementCandidate`] (inputs only) to a caller-supplied
//! reproduction predicate.  A successful predicate returns a freshly observed
//! [`OracleDisagreementArtifact`], which is admitted under the caller's
//! [`ResourceLimits`] and checked to describe the exact candidate before it can
//! replace the current best result.
//!
//! Candidate order is part of this API's deterministic behavior, but is not a
//! canonical wire format.  The reducer greedily restarts after each accepted
//! change and tries, in order: shorter instruction byte strings; simpler bytes
//! and addresses; removal of context, state, choices, and environment entries;
//! simpler exact-width bitvectors; optional choice correlations; scalar
//! environment values; and shorter context/environment text.  Architecture,
//! profile, field identities, exact bit widths, oracle identities, and observed
//! results are never fabricated by the reducer.
//!
//! The attempt budget counts reproduction-predicate calls.  Structural
//! candidate validation does not consume attempts, and no predicate call is
//! made after the budget is exhausted.  A zero budget is a valid no-op policy.

use core::fmt;

use architectura_core::ResourceLimits;

use crate::oracle::{
    ArtifactBits, EnvironmentInput, EnvironmentValue, InitialState, InstructionContext,
    OracleArtifactError, OracleDisagreementArtifact, OracleDisagreementPayload, OracleIdentity,
    OracleObservation, SuppliedChoice,
};

/// Maximum number of candidate executions performed by one minimization run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OracleMinimizationBudget {
    max_attempts: u32,
}

impl OracleMinimizationBudget {
    /// Construct an explicit attempt budget.  Zero requests validation only.
    #[must_use]
    pub const fn new(max_attempts: u32) -> Self {
        Self { max_attempts }
    }

    #[must_use]
    pub const fn max_attempts(self) -> u32 {
        self.max_attempts
    }
}

/// Inputs for one candidate rerun, without stale expected/actual observations.
///
/// Storage is private so later artifact fields can be added without turning
/// this runtime wrapper into another wire representation.  Accessors expose all
/// facts needed by a hardware, executable-model, or second-lifter runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleDisagreementCandidate {
    case_id: String,
    instruction: InstructionContext,
    initial_state: InitialState,
    supplied_choices: Vec<SuppliedChoice>,
    environment: Vec<EnvironmentInput>,
    expected_oracle: OracleIdentity,
    actual_oracle: OracleIdentity,
}

impl OracleDisagreementCandidate {
    fn from_artifact(artifact: &OracleDisagreementArtifact) -> Self {
        Self {
            case_id: artifact.case_id.clone(),
            instruction: artifact.instruction.clone(),
            initial_state: artifact.initial_state.clone(),
            supplied_choices: artifact.supplied_choices.clone(),
            environment: artifact.environment.clone(),
            expected_oracle: artifact.expected_oracle.clone(),
            actual_oracle: artifact.actual_oracle.clone(),
        }
    }

    #[must_use]
    pub fn case_id(&self) -> &str {
        &self.case_id
    }

    #[must_use]
    pub const fn instruction(&self) -> &InstructionContext {
        &self.instruction
    }

    #[must_use]
    pub const fn initial_state(&self) -> &InitialState {
        &self.initial_state
    }

    #[must_use]
    pub fn supplied_choices(&self) -> &[SuppliedChoice] {
        &self.supplied_choices
    }

    #[must_use]
    pub fn environment(&self) -> &[EnvironmentInput] {
        &self.environment
    }

    #[must_use]
    pub const fn expected_oracle(&self) -> &OracleIdentity {
        &self.expected_oracle
    }

    #[must_use]
    pub const fn actual_oracle(&self) -> &OracleIdentity {
        &self.actual_oracle
    }

    /// Build the header-independent payload for freshly observed candidate
    /// results.  Passing this to [`OracleDisagreementArtifact::new`] gives the
    /// reproduction predicate a short path to a correctly bound artifact.
    #[must_use]
    pub fn disagreement_payload(
        &self,
        expected: OracleObservation,
        actual: OracleObservation,
    ) -> OracleDisagreementPayload {
        OracleDisagreementPayload {
            case_id: self.case_id.clone(),
            instruction: self.instruction.clone(),
            initial_state: self.initial_state.clone(),
            supplied_choices: self.supplied_choices.clone(),
            environment: self.environment.clone(),
            expected_oracle: self.expected_oracle.clone(),
            actual_oracle: self.actual_oracle.clone(),
            expected,
            actual,
        }
    }

    fn apply_to(&self, artifact: &mut OracleDisagreementArtifact) {
        artifact.case_id.clone_from(&self.case_id);
        artifact.instruction.clone_from(&self.instruction);
        artifact.initial_state.clone_from(&self.initial_state);
        artifact.supplied_choices.clone_from(&self.supplied_choices);
        artifact.environment.clone_from(&self.environment);
        artifact.expected_oracle.clone_from(&self.expected_oracle);
        artifact.actual_oracle.clone_from(&self.actual_oracle);
    }

    fn matches_artifact(&self, artifact: &OracleDisagreementArtifact) -> Option<&'static str> {
        if self.case_id != artifact.case_id {
            return Some("case_id");
        }
        if self.instruction != artifact.instruction {
            return Some("instruction");
        }
        if self.initial_state != artifact.initial_state {
            return Some("initial_state");
        }
        if self.supplied_choices != artifact.supplied_choices {
            return Some("supplied_choices");
        }
        if self.environment != artifact.environment {
            return Some("environment");
        }
        if self.expected_oracle != artifact.expected_oracle {
            return Some("expected_oracle");
        }
        if self.actual_oracle != artifact.actual_oracle {
            return Some("actual_oracle");
        }
        None
    }
}

/// Result of executing both sides for one proposed candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OracleReproduction {
    /// The selected disagreement did not recur (including decode rejection or
    /// an unsupported candidate).
    NotReproduced,
    /// The disagreement recurred.  The artifact must contain fresh observations
    /// for the exact supplied candidate.
    Reproduced(Box<OracleDisagreementArtifact>),
}

impl OracleReproduction {
    /// Wrap a freshly observed disagreement without exposing the enum's storage
    /// choice at call sites.
    #[must_use]
    pub fn reproduced(artifact: OracleDisagreementArtifact) -> Self {
        Self::Reproduced(Box::new(artifact))
    }
}

/// Successful bounded minimization report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OracleMinimizationResult {
    artifact: OracleDisagreementArtifact,
    attempts: u32,
    accepted_reductions: u32,
    budget_exhausted: bool,
}

impl OracleMinimizationResult {
    #[must_use]
    pub const fn artifact(&self) -> &OracleDisagreementArtifact {
        &self.artifact
    }

    #[must_use]
    pub fn into_artifact(self) -> OracleDisagreementArtifact {
        self.artifact
    }

    #[must_use]
    pub const fn attempts(&self) -> u32 {
        self.attempts
    }

    #[must_use]
    pub const fn accepted_reductions(&self) -> u32 {
        self.accepted_reductions
    }

    /// `true` means another deterministic candidate existed when the explicit
    /// attempt budget was reached; the result is still the best admitted case
    /// found within that budget, but is not claimed to be a local fixed point.
    #[must_use]
    pub const fn budget_exhausted(&self) -> bool {
        self.budget_exhausted
    }
}

/// Failure before a minimized, self-consistent artifact can be returned.
#[derive(Debug)]
#[non_exhaustive]
pub enum OracleMinimizationError<E> {
    InvalidSeed(OracleArtifactError),
    InvalidCandidate(OracleArtifactError),
    Evaluator(E),
    InvalidReproduction(OracleArtifactError),
    ReproductionInputMismatch { field: &'static str },
    ReproductionHeaderMismatch,
}

impl<E: fmt::Display> fmt::Display for OracleMinimizationError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSeed(error) => write!(formatter, "invalid disagreement seed: {error}"),
            Self::InvalidCandidate(error) => {
                write!(formatter, "reducer produced an invalid candidate: {error}")
            }
            Self::Evaluator(error) => write!(formatter, "candidate evaluator failed: {error}"),
            Self::InvalidReproduction(error) => {
                write!(
                    formatter,
                    "candidate evaluator returned an invalid artifact: {error}"
                )
            }
            Self::ReproductionInputMismatch { field } => write!(
                formatter,
                "candidate evaluator returned observations bound to different {field}"
            ),
            Self::ReproductionHeaderMismatch => formatter
                .write_str("candidate evaluator changed the disagreement schema/version header"),
        }
    }
}

impl<E> std::error::Error for OracleMinimizationError<E>
where
    E: std::error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSeed(error)
            | Self::InvalidCandidate(error)
            | Self::InvalidReproduction(error) => Some(error),
            Self::Evaluator(error) => Some(error),
            Self::ReproductionInputMismatch { .. } | Self::ReproductionHeaderMismatch => None,
        }
    }
}

/// Greedily minimize one admitted oracle disagreement under an exact attempt
/// budget and a caller-owned reproduction predicate.
///
/// The predicate is the authority on whether the *same bug* reproduced.  It may
/// reject a candidate that still has some unrelated disagreement, which avoids
/// reducer-induced bug hopping.  Returning `Reproduced` is stronger than a
/// boolean: observations must be rerun and returned as a fresh canonical
/// artifact for the exact candidate.
pub fn minimize_oracle_disagreement<E>(
    seed: OracleDisagreementArtifact,
    limits: &ResourceLimits,
    budget: OracleMinimizationBudget,
    mut reproduce: impl FnMut(&OracleDisagreementCandidate) -> Result<OracleReproduction, E>,
) -> Result<OracleMinimizationResult, OracleMinimizationError<E>> {
    seed.validate(limits)
        .map_err(OracleMinimizationError::InvalidSeed)?;
    let mut reducer = Reducer {
        current: seed,
        limits,
        max_attempts: budget.max_attempts,
        attempts: 0,
        accepted_reductions: 0,
        reproduce: &mut reproduce,
    };

    loop {
        match reducer.reduce_once()? {
            PassOutcome::Accepted => {}
            PassOutcome::FixedPoint => return Ok(reducer.finish(false)),
            PassOutcome::Exhausted => return Ok(reducer.finish(true)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AttemptOutcome {
    Accepted,
    Rejected,
    Exhausted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PassOutcome {
    Accepted,
    FixedPoint,
    Exhausted,
}

struct Reducer<'a, F> {
    current: OracleDisagreementArtifact,
    limits: &'a ResourceLimits,
    max_attempts: u32,
    attempts: u32,
    accepted_reductions: u32,
    reproduce: &'a mut F,
}

impl<F, E> Reducer<'_, F>
where
    F: FnMut(&OracleDisagreementCandidate) -> Result<OracleReproduction, E>,
{
    fn finish(self, budget_exhausted: bool) -> OracleMinimizationResult {
        OracleMinimizationResult {
            artifact: self.current,
            attempts: self.attempts,
            accepted_reductions: self.accepted_reductions,
            budget_exhausted,
        }
    }

    fn candidate(&self) -> OracleDisagreementCandidate {
        OracleDisagreementCandidate::from_artifact(&self.current)
    }

    fn attempt(
        &mut self,
        candidate: OracleDisagreementCandidate,
    ) -> Result<AttemptOutcome, OracleMinimizationError<E>> {
        if self.attempts >= self.max_attempts {
            return Ok(AttemptOutcome::Exhausted);
        }

        // Reuse the current fresh observations only for structural admission of
        // the input candidate.  They are never returned after an accepted input
        // change; acceptance requires a freshly returned artifact below.
        let mut structural = self.current.clone();
        candidate.apply_to(&mut structural);
        structural
            .validate(self.limits)
            .map_err(OracleMinimizationError::InvalidCandidate)?;

        self.attempts += 1;
        match (self.reproduce)(&candidate).map_err(OracleMinimizationError::Evaluator)? {
            OracleReproduction::NotReproduced => Ok(AttemptOutcome::Rejected),
            OracleReproduction::Reproduced(artifact) => {
                let artifact = *artifact;
                artifact
                    .validate(self.limits)
                    .map_err(OracleMinimizationError::InvalidReproduction)?;
                if artifact.schema != self.current.schema
                    || artifact.version != self.current.version
                    || artifact.core_canonical_wire_revision
                        != self.current.core_canonical_wire_revision
                {
                    return Err(OracleMinimizationError::ReproductionHeaderMismatch);
                }
                if let Some(field) = candidate.matches_artifact(&artifact) {
                    return Err(OracleMinimizationError::ReproductionInputMismatch { field });
                }
                self.current = artifact;
                self.accepted_reductions += 1;
                Ok(AttemptOutcome::Accepted)
            }
        }
    }

    fn accept_or_continue(outcome: AttemptOutcome) -> Result<(), PassOutcome> {
        match outcome {
            AttemptOutcome::Accepted => Err(PassOutcome::Accepted),
            AttemptOutcome::Rejected => Ok(()),
            AttemptOutcome::Exhausted => Err(PassOutcome::Exhausted),
        }
    }

    fn attempt_for_pass(
        &mut self,
        candidate: OracleDisagreementCandidate,
    ) -> Result<(), PassControl<E>> {
        let outcome = self.attempt(candidate).map_err(PassControl::Error)?;
        Self::accept_or_continue(outcome).map_err(PassControl::Outcome)
    }

    fn reduce_once(&mut self) -> Result<PassOutcome, OracleMinimizationError<E>> {
        match self.reduce_once_inner() {
            Ok(()) => Ok(PassOutcome::FixedPoint),
            Err(PassControl::Outcome(outcome)) => Ok(outcome),
            Err(PassControl::Error(error)) => Err(error),
        }
    }

    fn reduce_once_inner(&mut self) -> Result<(), PassControl<E>> {
        macro_rules! attempt {
            ($candidate:expr) => {{
                self.attempt_for_pass($candidate)?;
            }};
        }

        let byte_len = self.current.instruction.bytes.len();
        for new_len in 1..byte_len {
            let mut candidate = self.candidate();
            candidate.instruction.bytes.truncate(new_len);
            attempt!(candidate);
        }
        for index in 0..byte_len {
            let byte = self.current.instruction.bytes[index];
            for replacement in byte_replacements(byte) {
                let mut candidate = self.candidate();
                candidate.instruction.bytes[index] = replacement;
                attempt!(candidate);
            }
        }

        for address in scalar_replacements(self.current.instruction.address) {
            let mut candidate = self.candidate();
            candidate.instruction.address = address;
            attempt!(candidate);
        }

        remove_vector_candidates!(self, attempt, instruction.context);
        remove_vector_candidates!(self, attempt, initial_state.registers);
        remove_vector_candidates!(self, attempt, initial_state.flags);
        remove_vector_candidates!(self, attempt, initial_state.memory);
        remove_vector_candidates!(self, attempt, supplied_choices);
        remove_vector_candidates!(self, attempt, environment);

        for path in self.bit_paths() {
            self.reduce_bits(path)?;
        }

        for index in 0..self.current.supplied_choices.len() {
            if self.current.supplied_choices[index].correlation.is_some() {
                let mut candidate = self.candidate();
                candidate.supplied_choices[index].correlation = None;
                attempt!(candidate);
            }
        }

        for index in 0..self.current.environment.len() {
            match &self.current.environment[index].value {
                EnvironmentValue::Boolean(true) => {
                    let mut candidate = self.candidate();
                    candidate.environment[index].value = EnvironmentValue::Boolean(false);
                    attempt!(candidate);
                }
                EnvironmentValue::Unsigned(value) => {
                    for replacement in scalar_replacements(*value) {
                        let mut candidate = self.candidate();
                        candidate.environment[index].value =
                            EnvironmentValue::Unsigned(replacement);
                        attempt!(candidate);
                    }
                }
                EnvironmentValue::Text(_)
                | EnvironmentValue::Bits(_)
                | EnvironmentValue::Boolean(false) => {}
            }
        }

        for index in 0..self.current.instruction.context.len() {
            let value = self.current.instruction.context[index].value.clone();
            for replacement in text_replacements(&value) {
                let mut candidate = self.candidate();
                candidate.instruction.context[index].value = replacement;
                attempt!(candidate);
            }
        }
        for index in 0..self.current.environment.len() {
            let EnvironmentValue::Text(value) = &self.current.environment[index].value else {
                continue;
            };
            let value = value.clone();
            for replacement in text_replacements(&value) {
                let mut candidate = self.candidate();
                candidate.environment[index].value = EnvironmentValue::Text(replacement);
                attempt!(candidate);
            }
        }

        Ok(())
    }

    fn reduce_bits(&mut self, path: BitsPath) -> Result<(), PassControl<E>> {
        let original = bits_at_artifact(&self.current, path).clone();
        let zero = vec![0; original.limbs.len()];
        if original.limbs != zero {
            self.attempt_bits(path, zero.clone())?;
        }

        let mut one = vec![0; original.limbs.len()];
        if let Some(low) = one.first_mut() {
            *low = 1;
        }
        let original_is_zero = original.limbs.iter().all(|limb| *limb == 0);
        let original_is_one = original.limbs == one;
        if !original_is_zero && !original_is_one {
            self.attempt_bits(path, one.clone())?;
        }

        for limb in (0..original.limbs.len()).rev() {
            if original.limbs[limb] == 0 {
                continue;
            }
            let mut replacement = original.limbs.clone();
            replacement[limb] = 0;
            if replacement != zero && replacement != one {
                self.attempt_bits(path, replacement)?;
            }
        }

        for bit in (0..usize::from(original.bits)).rev() {
            let limb = bit / 64;
            let offset = bit % 64;
            if original.limbs[limb] & (1_u64 << offset) == 0 {
                continue;
            }
            // Clearing the only bit in a limb duplicates the whole-limb
            // candidate above (or zero/one), so do not spend another attempt.
            if original.limbs[limb].count_ones() == 1 {
                continue;
            }
            let mut replacement = original.limbs.clone();
            replacement[limb] &= !(1_u64 << offset);
            if replacement != zero && replacement != one {
                self.attempt_bits(path, replacement)?;
            }
        }
        Ok(())
    }

    fn attempt_bits(
        &mut self,
        path: BitsPath,
        replacement: Vec<u64>,
    ) -> Result<(), PassControl<E>> {
        let bits = bits_at_artifact(&self.current, path).bits;
        let mut candidate = self.candidate();
        *bits_at_candidate_mut(&mut candidate, path) = ArtifactBits {
            bits,
            limbs: replacement,
        };
        self.attempt_for_pass(candidate)
    }

    fn bit_paths(&self) -> Vec<BitsPath> {
        let mut paths = Vec::new();
        for index in 0..self.current.initial_state.registers.len() {
            paths.push(BitsPath::Register(index));
        }
        for index in 0..self.current.initial_state.flags.len() {
            paths.push(BitsPath::Flag(index));
        }
        for index in 0..self.current.initial_state.memory.len() {
            paths.push(BitsPath::MemoryAddress(index));
            paths.push(BitsPath::MemoryValue(index));
        }
        for index in 0..self.current.supplied_choices.len() {
            paths.push(BitsPath::Choice(index));
        }
        for (index, input) in self.current.environment.iter().enumerate() {
            if matches!(input.value, EnvironmentValue::Bits(_)) {
                paths.push(BitsPath::Environment(index));
            }
        }
        paths
    }
}

enum PassControl<E> {
    Outcome(PassOutcome),
    Error(OracleMinimizationError<E>),
}

macro_rules! remove_vector_candidates {
    ($self:ident, $attempt:ident, $($field:ident).+) => {{
        let length = $self.current.$($field).+.len();
        if length != 0 {
            let mut candidate = $self.candidate();
            candidate.$($field).+.clear();
            $attempt!(candidate);
        }
        if length > 1 {
            for index in 0..length {
                let mut candidate = $self.candidate();
                candidate.$($field).+.remove(index);
                $attempt!(candidate);
            }
        }
    }};
}

use remove_vector_candidates;

fn byte_replacements(value: u8) -> Vec<u8> {
    let mut replacements = Vec::new();
    push_distinct(&mut replacements, value, 0);
    if value > 1 {
        push_distinct(&mut replacements, value, 1);
    }
    for bit in (0..8).rev() {
        if value & (1 << bit) != 0 {
            push_distinct(&mut replacements, value, value & !(1 << bit));
        }
    }
    replacements
}

fn scalar_replacements(value: u64) -> Vec<u64> {
    let mut replacements = Vec::new();
    push_distinct(&mut replacements, value, 0);
    if value > 1 {
        push_distinct(&mut replacements, value, 1);
    }
    for bit in (0..64).rev() {
        if value & (1_u64 << bit) != 0 {
            push_distinct(&mut replacements, value, value & !(1_u64 << bit));
        }
    }
    replacements
}

fn text_replacements(value: &str) -> impl Iterator<Item = String> + '_ {
    value
        .char_indices()
        .skip(1)
        .map(|(end, _)| value[..end].to_owned())
}

fn push_distinct<T: PartialEq>(values: &mut Vec<T>, original: T, candidate: T) {
    if candidate != original && !values.contains(&candidate) {
        values.push(candidate);
    }
}

#[derive(Clone, Copy, Debug)]
enum BitsPath {
    Register(usize),
    Flag(usize),
    MemoryAddress(usize),
    MemoryValue(usize),
    Choice(usize),
    Environment(usize),
}

fn bits_at_artifact(artifact: &OracleDisagreementArtifact, path: BitsPath) -> &ArtifactBits {
    match path {
        BitsPath::Register(index) => &artifact.initial_state.registers[index].value,
        BitsPath::Flag(index) => &artifact.initial_state.flags[index].value,
        BitsPath::MemoryAddress(index) => &artifact.initial_state.memory[index].address,
        BitsPath::MemoryValue(index) => &artifact.initial_state.memory[index].value,
        BitsPath::Choice(index) => &artifact.supplied_choices[index].value,
        BitsPath::Environment(index) => {
            let EnvironmentValue::Bits(value) = &artifact.environment[index].value else {
                unreachable!("bit paths are built only for bit-valued environment inputs")
            };
            value
        }
    }
}

fn bits_at_candidate_mut(
    candidate: &mut OracleDisagreementCandidate,
    path: BitsPath,
) -> &mut ArtifactBits {
    match path {
        BitsPath::Register(index) => &mut candidate.initial_state.registers[index].value,
        BitsPath::Flag(index) => &mut candidate.initial_state.flags[index].value,
        BitsPath::MemoryAddress(index) => &mut candidate.initial_state.memory[index].address,
        BitsPath::MemoryValue(index) => &mut candidate.initial_state.memory[index].value,
        BitsPath::Choice(index) => &mut candidate.supplied_choices[index].value,
        BitsPath::Environment(index) => {
            let EnvironmentValue::Bits(value) = &mut candidate.environment[index].value else {
                unreachable!("bit paths are built only for bit-valued environment inputs")
            };
            value
        }
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use architectura_core::ResourceLimits;

    use super::*;
    use crate::oracle::{
        ContextEntry, MemoryBits, NamedBits, OracleCompletion, OracleEvent, OracleEventKind,
        OracleStateDelta,
    };

    fn observation(value: u64) -> OracleObservation {
        let value = ArtifactBits::from_u64(value, 64);
        OracleObservation {
            state_delta: OracleStateDelta {
                registers: vec![NamedBits {
                    name: "rax".to_owned(),
                    value: value.clone(),
                }],
                ..OracleStateDelta::default()
            },
            events: vec![OracleEvent {
                ordinal: 0,
                event: OracleEventKind::RegisterWrite {
                    register: "rax".to_owned(),
                    value,
                    policy: "replace".to_owned(),
                },
            }],
            completion: OracleCompletion::Control {
                control: "fallthrough".to_owned(),
                target: Some(ArtifactBits::from_u64(0x1003, 64)),
            },
        }
    }

    fn seed(limits: &ResourceLimits) -> OracleDisagreementArtifact {
        OracleDisagreementArtifact::new(
            OracleDisagreementPayload {
                case_id: "minimize.test".to_owned(),
                instruction: InstructionContext {
                    architecture: "x86".to_owned(),
                    profile: "long64".to_owned(),
                    context: vec![
                        ContextEntry {
                            key: "decoder".to_owned(),
                            value: "iced".to_owned(),
                        },
                        ContextEntry {
                            key: "mode".to_owned(),
                            value: "64".to_owned(),
                        },
                    ],
                    address: 0x1000,
                    bytes: vec![1, 0xaa, 0xbb],
                },
                initial_state: InitialState {
                    registers: vec![
                        NamedBits {
                            name: "rax".to_owned(),
                            value: ArtifactBits::from_u64(0x101, 64),
                        },
                        NamedBits {
                            name: "rbx".to_owned(),
                            value: ArtifactBits::from_u64(0x222, 64),
                        },
                    ],
                    flags: vec![NamedBits {
                        name: "zf".to_owned(),
                        value: ArtifactBits::from_u64(1, 1),
                    }],
                    memory: vec![MemoryBits {
                        address_space: "data".to_owned(),
                        address: ArtifactBits::from_u64(0x4000, 64),
                        value: ArtifactBits::from_u64(0x33, 8),
                    }],
                },
                supplied_choices: vec![SuppliedChoice {
                    site: "choice.0".to_owned(),
                    kind: "implementation".to_owned(),
                    scope: "instruction".to_owned(),
                    correlation: Some(7),
                    value: ArtifactBits::from_u64(3, 2),
                }],
                environment: vec![
                    EnvironmentInput {
                        name: "model".to_owned(),
                        value: EnvironmentValue::Text("native".to_owned()),
                    },
                    EnvironmentInput {
                        name: "seed".to_owned(),
                        value: EnvironmentValue::Unsigned(99),
                    },
                ],
                expected_oracle: OracleIdentity {
                    name: "hardware".to_owned(),
                    version: "1".to_owned(),
                    model_revision: "cpu".to_owned(),
                },
                actual_oracle: OracleIdentity {
                    name: "archsem".to_owned(),
                    version: "1".to_owned(),
                    model_revision: "semantics".to_owned(),
                },
                expected: observation(1),
                actual: observation(2),
            },
            limits,
        )
        .unwrap()
    }

    fn fresh(
        candidate: &OracleDisagreementCandidate,
        limits: &ResourceLimits,
    ) -> OracleDisagreementArtifact {
        OracleDisagreementArtifact::new(
            candidate.disagreement_payload(observation(1), observation(2)),
            limits,
        )
        .unwrap()
    }

    #[test]
    fn attempt_budget_is_exact_and_candidate_order_is_deterministic() {
        let limits = ResourceLimits::STANDARD;
        let mut observed = Vec::new();
        let result = minimize_oracle_disagreement(
            seed(&limits),
            &limits,
            OracleMinimizationBudget::new(2),
            |candidate| -> Result<_, Infallible> {
                observed.push(candidate.instruction().bytes.clone());
                Ok(OracleReproduction::NotReproduced)
            },
        )
        .unwrap();

        assert_eq!(observed, vec![vec![1], vec![1, 0xaa]]);
        assert_eq!(result.attempts(), 2);
        assert_eq!(result.accepted_reductions(), 0);
        assert!(result.budget_exhausted());
        assert_eq!(result.artifact().instruction.bytes, vec![1, 0xaa, 0xbb]);
    }

    #[test]
    fn greedy_reduction_returns_fresh_canonical_artifact() {
        let limits = ResourceLimits::STANDARD;
        let result = minimize_oracle_disagreement(
            seed(&limits),
            &limits,
            OracleMinimizationBudget::new(1_000),
            |candidate| -> Result<_, Infallible> {
                let required_rax = candidate
                    .initial_state()
                    .registers
                    .iter()
                    .find(|entry| entry.name == "rax")
                    .is_some_and(|entry| entry.value.limbs.first().copied() == Some(1));
                if candidate.instruction().bytes.first() == Some(&1) && required_rax {
                    Ok(OracleReproduction::reproduced(fresh(candidate, &limits)))
                } else {
                    Ok(OracleReproduction::NotReproduced)
                }
            },
        )
        .unwrap();

        let artifact = result.artifact();
        artifact.validate(&limits).unwrap();
        assert!(!result.budget_exhausted());
        assert!(result.accepted_reductions() > 0);
        assert_eq!(artifact.instruction.bytes, vec![1]);
        assert_eq!(artifact.instruction.address, 0);
        assert!(artifact.instruction.context.is_empty());
        assert_eq!(artifact.initial_state.registers.len(), 1);
        assert_eq!(artifact.initial_state.registers[0].name, "rax");
        assert_eq!(artifact.initial_state.registers[0].value.limbs, vec![1]);
        assert!(artifact.initial_state.flags.is_empty());
        assert!(artifact.initial_state.memory.is_empty());
        assert!(artifact.supplied_choices.is_empty());
        assert!(artifact.environment.is_empty());
    }

    #[test]
    fn invalid_seed_precedes_every_predicate_call() {
        let limits = ResourceLimits::STANDARD;
        let mut invalid = seed(&limits);
        invalid.instruction.bytes.clear();
        let mut called = false;
        let error = minimize_oracle_disagreement(
            invalid,
            &limits,
            OracleMinimizationBudget::new(10),
            |_| -> Result<_, Infallible> {
                called = true;
                Ok(OracleReproduction::NotReproduced)
            },
        )
        .unwrap_err();
        assert!(matches!(error, OracleMinimizationError::InvalidSeed(_)));
        assert!(!called);
    }

    #[test]
    fn stale_or_misbound_reproduction_is_rejected() {
        let limits = ResourceLimits::STANDARD;
        let error = minimize_oracle_disagreement(
            seed(&limits),
            &limits,
            OracleMinimizationBudget::new(1),
            |candidate| -> Result<_, Infallible> {
                let mut wrong = fresh(candidate, &limits);
                wrong.instruction.address ^= 1;
                Ok(OracleReproduction::reproduced(wrong))
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            OracleMinimizationError::ReproductionInputMismatch {
                field: "instruction"
            }
        ));

        let error = minimize_oracle_disagreement(
            seed(&limits),
            &limits,
            OracleMinimizationBudget::new(1),
            |candidate| -> Result<_, Infallible> {
                let mut invalid = fresh(candidate, &limits);
                invalid.actual.clone_from(&invalid.expected);
                Ok(OracleReproduction::reproduced(invalid))
            },
        )
        .unwrap_err();
        assert!(matches!(
            error,
            OracleMinimizationError::InvalidReproduction(_)
        ));
    }

    #[test]
    fn zero_budget_is_a_valid_no_op() {
        let limits = ResourceLimits::STANDARD;
        let original = seed(&limits);
        let result = minimize_oracle_disagreement(
            original.clone(),
            &limits,
            OracleMinimizationBudget::new(0),
            |_| -> Result<_, Infallible> { panic!("zero budget must not call the predicate") },
        )
        .unwrap();
        assert_eq!(result.artifact(), &original);
        assert_eq!(result.attempts(), 0);
        assert!(result.budget_exhausted());
    }
}
