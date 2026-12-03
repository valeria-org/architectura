# architectura

Standalone, IR-agnostic instruction-semantics framework for lifting, executing, simplifying, and verifying native machine code and virtual-machine bytecode in Rust.

- **Interactive Playground & Book:** <https://valeria-org.github.io/architectura/>
- **Repository:** <https://github.com/valeria-org/architectura>

## Quick Start

```toml
[dependencies]
architectura = { version = "0.1", features = ["x86", "arm64"] }
```

### Cargo Features

- **Default (`ir`, `simplify`, `record`, `reference`, `symex`):** Target-neutral RTL/SSA IR, integer/known-bits simplification, deterministic action recording, concrete reference evaluation, and bounded symbolic & concolic execution (`bitwright`; `wasm32`-compatible, zero decoder dependencies).
- **Native ISAs:**
  - `x86` — x86 / x86-64 semantics + `iced-x86` decoder (`x86-semantics` for decoder-free tables)
  - `arm64` — AArch64 / SVE / SME semantics + `fARM64` decoder (`arm64-semantics` for decoder-free tables; `arm64-guest` for `reference` guest state)
- **Bytecode VMs:**
  - `wasm` — WebAssembly (`fWASM`)
  - `evm` — Ethereum Virtual Machine (`evm-disassembler`)
  - `cil` — ECMA-335 .NET CIL (`fNET` + `cildec`)
  - `lua` / `lua-runtime` — PUC-Rio Lua 5.1–5.4 & LuaJIT 2.1 (`fLUA`)
  - `python` — CPython 3.11.9 wordcode
- **Optional Backends & Serialization:**
  - `transform-check` — Translation-validation helpers for IR and function rewrites (over `symex`)
  - `llvm` — LLVM 21 IR backend (`llvm-sys`)
  - `serde` — JSON / RON serialization across core, record, and symex artifacts
  - `full` — Enables all pure-Rust modules, ISAs/VMs, `symex`, and `serde`

## License

Licensed under the [MIT License](LICENSE). All workspace crates and dependencies—including `bitwright`—are MIT-licensed (`evm-disassembler` is `MIT OR Apache-2.0`).
