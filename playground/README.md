# Architectura Semantics Playground (`playground/`)

Self-contained WebAssembly sandbox for lifting instruction sequences, visualizing multi-stage simplification (including dead flag removal and flag fusion), and concretely stepping through machine code and VM bytecode directly in the browser with zero backend server or npm build step.

## Features

- **Architectures**: `x86-64` (`LONG64`), `x86-32` (`PROT32`), `x86-16` (`REAL16`), `AArch64` (`A64`), `EVM` (`Osaka` CFG), and `WebAssembly` (full `.wasm` modules or auto-wrapped raw function bodies).
- **Multi-Instruction Sequence Interaction & 4-Stage Simplification**: Lifts full sequences into `architectura::ir::Function` CFGs and captures inspectable snapshots across **Stage 0 (Raw Lifted)** → **Stage 1 (Local Simplify)** → **Stage 2 (Forward & SCCP)** → **Stage 3 (Flag Fusion & Dead Flag Removal)**, with toggleable ghosted/removed diff views and Exit-Liveness controls.
- **5 Interactive Views**:
  1. **Storyboard** — ordered operations grouped by basic block, colored input chips, "What It Modifies" panel, and live dependency tracing.
  2. **Flow Graph** — pan/zoom SVG Bezier interaction graphs across instructions (showing register flow, flag flow, and overwritten dead writes) and 3-column single-instruction graphs.
  3. **Spec & Matrix** — structured readable operations synced with a zero-crossing *Modifies × Reads* table.
  4. **Bit-Level RTL** — zoomable unified whole-sequence RTL dataflow graph across basic blocks with cross-instruction handoff wires and causal-cone tracing, plus synced single-instruction RTL DAG, raw vs. simplified diff, fired `RuleId` rewrites, Known Bits (`0`/`1`/`?`), Demanded Bits, parent register write masks (`ZeroExtend`/`Merge`), `Choice` / `Fidelity` / `Memory` contracts, `SemProgram`, and `ActionRecorder` JSON.
  5. **Bytes** — follow an executed load to the instruction encoding, initial memory row, implicit zero or store that supplied each byte. Follow a store to later reads or to the value it replaced.
- **Concrete Execution & Stepper Sandbox (`architectura::reference`)**: 34 curated presets (52 runnable concrete scenarios) across all 6 targets, plus live register/flag/memory initialization and forward/backward stepping with `old → new` deltas, branch outcomes, traps, and observed choices.

## Try the byte inspector

Select **x86-64 → Code as data**. The first instruction reads the byte at `0x401009` into EAX. Select **DCE** and follow **Image · I1 +2**. The second instruction's write to ECX disappears because the next instruction clears it. Its encoding still supplies `0x33`. Switch to the override scenario to read `0x7e` instead. This changes the concrete execution and prevents static forwarding from the original image.

To inspect a load spanning two instructions, keep both options checked, select the original memory scenario and paste `8b 05 03 00 00 00 b9 44 33 22 11 31 c9`. The table shows `22 11` from I1 and `31 c9` from I2. The 32-bit result is `0xc9311122`.

In **Stack bytes**, a four-byte store and a one-byte patch supply `44 aa 22 11`. Select `aa` to see the store that replaced `33`. The other three bytes link to the original store. The value in EAX is `0x1122aa44`.

Press **5** to open Bytes or follow a memory link from the storyboard or stepper. The trace always executes the raw lift. A store that rolled back is marked uncommitted. The inspector records up to 16,384 bytes of complete memory events per run and flags truncation. The stepper continues to execute after that limit.

The two native controls default to off for a fresh input. Examples can enable them explicitly.

- **Map code as data** (`sandbox.map_code`) makes the original input readable at the selected base. Initial memory rows take precedence, then executed stores. Writes affect data memory only. The sandbox does not re-decode modified instructions.
- **Forward loads** (`sequence.forward_memory`) allows the Forward stage to assume private, non-faulting ordinary stack RAM and fixed, readable image bytes. It never uses the concrete register values or manual memory entries as constants. The browser skips stack analysis when block count times total bytes accessed by ordinary loads and stores exceeds 131,072. This bounds the estimated number of stack cells per dataflow map.

The existing sandbox still needs a concrete model for each architecture-specific intrinsic. For example, an AArch64 load that requires `aarch64.memory.address` stops before the access. The inspector shows the reason for incomplete execution and only lists accesses that actually occurred.

See [byte provenance and measurements](../docs/byte-provenance.md) for native queries, restrictions and benchmark commands.

## Building & Running Locally

Ensure Rust `1.100.0` and the `wasm32-unknown-unknown` target are installed:

```sh
rustup target add wasm32-unknown-unknown
cargo build --manifest-path playground/Cargo.toml --target wasm32-unknown-unknown --release
```

Copy the compiled WebAssembly module alongside the static frontend and serve over HTTP:

```sh
cp playground/target/wasm32-unknown-unknown/release/architectura_playground.wasm playground/web/
python3 -m http.server --directory playground/web 8080
```

Then open `http://localhost:8080`.

## Running Tests

```sh
cargo test --manifest-path playground/Cargo.toml
```
