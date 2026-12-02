# Test fixtures

Both images are copied verbatim from the `cildec` repository at commit
`e98fb1f50573e450f568d530d9876d83431f1a32`
(https://github.com/valeria-org/cildec), where they are built deterministically
by the .NET SDK pinned in its `global.json` (10.0.401) and compared field by
field against System.Reflection.Metadata.

| File | SHA-256 | Source |
|---|---|---|
| `Features.dll` | `365ff29ceda0c22d21b34b75c1c5dfa3d31e74c674b7036b71027b5d16f94de0` | `fixtures/src/Features/Features.cs` (C#) |
| `IlFeatures.dll` | `833649609b2132c0215ba4acf37260fd82fdaeef67d12b35048923e1a52b3083` | `tools/gen-fixtures/Program.cs` (System.Reflection.Emit) |

`Features.dll` covers generics, explicit and sequential layout, P/Invoke,
function pointers, pointers and byrefs, pinned locals, every `ldc`/`conv`
form, `switch`, nested `try`/`finally`, filters, `constrained.`, and
`volatile.`. `IlFeatures.dll` covers what C# will not emit: vararg calls,
`calli`, `fault` handlers, and nested exception regions.

Regenerate by rebuilding them in the `cildec` repository and copying the
result; do not edit them here.
