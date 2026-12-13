# architectura

Standalone, IR-agnostic instruction-semantics framework for lifting, executing, simplifying, and verifying native machine code and virtual-machine bytecode in Rust.

- **Interactive Playground & Book:** <https://valeria-org.github.io/architectura/>
- **Repository:** <https://github.com/valeria-org/architectura>

## Quick Start

```toml
[dependencies]
architectura = { version = "0.6", features = ["x86", "arm64"] }
```

### Cargo Features

- The Rust defaults for 0.6 are `ir`, `simplify`, `record` and `reference`. They provide target-neutral RTL/SSA, simplification, recording and concrete execution without Bitwright or decoders.
- The 0.4 series also enables `symex` by default. To retain bounded symbolic execution, concolic execution and proof obligations, add `symex` explicitly before upgrading. The `full` feature includes it.
- `symex-interop` is an experimental opt-in for comparing scalar observations in a caller-owned Bitwright context. It enables `symex`.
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
  - `pcode` — Experimental raw P-Code export for a subset of little-endian AArch64 instructions. Enable separately from `full`.
  - `llvm` — LLVM 21 IR backend (`llvm-sys`)
  - `serde` — JSON / RON serialization across core, record, and symex artifacts
  - `full` — Enables portable lifting, ISAs/VMs, `symex`, and `serde`

## License

The `architectura` crate is available under the [MIT License](LICENSE). Dependencies retain their own licenses and notices.
