//! Human-readable formatting for semantic programs.
//!
//! This is a diagnostic surface, not a persistence format. Canonical hashes and
//! serialized artifacts continue to use the versioned canonical/owned schemas.
//! The formatter keeps structured bodies on separate indented lines so an
//! inspection tool can show the selected program without flattening control.

use core::fmt;

use crate::vm::{EffectSpecRef, MicroOpRef, SemProgramRef};

/// A display wrapper for one borrowed semantic program.
#[derive(Clone, Copy)]
pub struct SemProgramDisplay<'program, 'data> {
    program: &'program SemProgramRef<'data>,
}

impl<'program, 'data> SemProgramDisplay<'program, 'data> {
    #[must_use]
    pub const fn new(program: &'program SemProgramRef<'data>) -> Self {
        Self { program }
    }
}

impl fmt::Display for SemProgramDisplay<'_, '_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        format_program(self.program, 0, formatter)
    }
}

/// Wrap a semantic program for human-readable [`fmt::Display`] output.
#[must_use]
pub const fn display_sem_program<'program, 'data>(
    program: &'program SemProgramRef<'data>,
) -> SemProgramDisplay<'program, 'data> {
    SemProgramDisplay::new(program)
}

fn indentation(formatter: &mut fmt::Formatter<'_>, depth: usize) -> fmt::Result {
    for _ in 0..depth {
        formatter.write_str("  ")?;
    }
    Ok(())
}

fn format_program(
    program: &SemProgramRef<'_>,
    depth: usize,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    indentation(formatter, depth)?;
    write!(formatter, "program")?;
    if let Some(identity) = program.explicit_identity() {
        write!(formatter, " {identity}")?;
    }
    writeln!(
        formatter,
        "@{} slots={} {{",
        program.revision().get(),
        program.n_slots
    )?;
    format_ops(program.ops, depth + 1, formatter)?;
    indentation(formatter, depth)?;
    formatter.write_str("}")
}

fn format_ops(
    operations: &[MicroOpRef<'_>],
    depth: usize,
    formatter: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    for (index, operation) in operations.iter().enumerate() {
        indentation(formatter, depth)?;
        write!(formatter, "{index:04}: ")?;
        match operation {
            MicroOpRef::StaticIf { pred, then, els } => {
                writeln!(formatter, "static_if {pred:?} {{")?;
                format_ops(then, depth + 1, formatter)?;
                indentation(formatter, depth)?;
                writeln!(formatter, "}} else {{")?;
                format_ops(els, depth + 1, formatter)?;
                indentation(formatter, depth)?;
                writeln!(formatter, "}}")?;
            }
            MicroOpRef::Unroll { count, body } => {
                writeln!(formatter, "unroll {count:?} {{")?;
                format_ops(body, depth + 1, formatter)?;
                indentation(formatter, depth)?;
                writeln!(formatter, "}}")?;
            }
            MicroOpRef::VLoop {
                count,
                count_bits,
                max,
                active,
                body,
            } => {
                writeln!(
                    formatter,
                    "vloop count=%{count}:{count_bits} max={max:?} active=%{active} {{"
                )?;
                format_ops(body, depth + 1, formatter)?;
                indentation(formatter, depth)?;
                writeln!(formatter, "}}")?;
            }
            MicroOpRef::Return(EffectSpecRef::Rep { cond, body, latch }) => {
                writeln!(formatter, "return rep cond=%{cond} body=")?;
                format_program(body, depth + 1, formatter)?;
                writeln!(formatter)?;
                indentation(formatter, depth + 1)?;
                writeln!(formatter, "latch=")?;
                format_program(latch, depth + 2, formatter)?;
                writeln!(formatter)?;
            }
            _ => writeln!(formatter, "{operation:?}")?,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::{BuildPred, EffectSpecRef, ImmExprRef, MicroOpRef};
    use crate::SemanticProgramRevision;

    #[test]
    fn formatter_retains_identity_revision_slots_and_structure() {
        const THEN: &[MicroOpRef<'static>] = &[MicroOpRef::Const {
            dst: 0,
            val: ImmExprRef::Lit(1),
            w: ImmExprRef::Lit(8),
        }];
        const ELSE: &[MicroOpRef<'static>] = &[MicroOpRef::Const {
            dst: 0,
            val: ImmExprRef::Lit(0),
            w: ImmExprRef::Lit(8),
        }];
        const OPS: &[MicroOpRef<'static>] = &[
            MicroOpRef::StaticIf {
                pred: BuildPred::DstWidthEq(8),
                then: THEN,
                els: ELSE,
            },
            MicroOpRef::Return(EffectSpecRef::FallThrough),
        ];
        const PROGRAM: SemProgramRef<'static> = SemProgramRef::new(1, OPS)
            .with_identity("format.fixture")
            .with_revision(SemanticProgramRevision::new(7));

        let text = display_sem_program(&PROGRAM).to_string();
        assert!(text.starts_with("program format.fixture@7 slots=1 {\n"));
        assert!(text.contains("0000: static_if DstWidthEq(8) {"));
        assert!(text.contains("  } else {"));
        assert!(text.contains("0001: Return(FallThrough)"));
    }
}
