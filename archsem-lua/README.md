# archsem-lua

Lua and LuaJIT bytecode decoding and ASEM-backed lifting for
[Architectura](https://github.com/valeria-org/architectura), using
[`fLUA`](https://crates.io/crates/fLUA) for Lua 5.1, 5.2, 5.3, 5.4, classic
LuaJIT 2.1, and LuaJIT 2.1's bit-operator dialect (used by
[`lua-rs`](https://github.com/valeria-org/lua-rs)).

## Usage

Add `archsem-lua` to your `Cargo.toml` (the `lua` feature is enabled by default):

```toml
[dependencies]
archsem-lua = "0.1"
```

Optional Cargo features:

- `lua` (default): `LuaModule` chunk parsing, `LuaDecoder`, and CFG lifting into `archsem-ir`.
- `runtime`: enables concrete execution via `archsem-ref` (`LuaRuntime`, `RuntimeEnvironment`).

### Lifting a chunk

```rust
use archsem_core::ResourceLimits;
use archsem_lua::{LuaModule, lift_function_cfg};

# fn analyze(bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
let module = LuaModule::parse(bytes)?;
let root = module.root_index();
let decoded = module.decode_function(root)?;
let lifted = lift_function_cfg(&module, root, &ResourceLimits::STANDARD)?;
# Ok(())
# }
```

### Concrete execution (`runtime` feature)

```rust
use archsem_lua::{LuaModule, runtime::{HeapLimits, LuaRuntime, RuntimeEnvironment, RunConfig}};
use archsem_ref::ConcreteEnvironment;

# fn execute(bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
let module = LuaModule::parse(bytes)?;
let mut runtime = LuaRuntime::new(&module, HeapLimits::default())?;
let entry = runtime.load_root()?;
let mut environment = RuntimeEnvironment::new(ConcreteEnvironment::new(), runtime);
let returned_values = environment.run(entry, &[], RunConfig::default())?;
# Ok(())
# }
```

For host-controlled cooperative runs, `start_run`, `resume_run`,
`resume_yielded`, `park_run`, and `select_run` allow pausing and resuming across
instruction quanta, native callbacks, and guest coroutines.

## Semantic model

- **Source of truth**: all semantics are authored in Asem under `semantics/lua/` in the [Architectura repository](https://github.com/valeria-org/architectura) and compiled into checked-in Rust with `archsemc`.
- **Boxed frame representation**: frame slots are 128-bit tagged values (`tag` in high 64 bits, payload in low 64 bits) addressed in `LUA_STATE_SPACE` relative to `LUA_FRAME`, with `LUA_LINK` and temporary system registers in bank 7.
- **Dialects & numeric profiles**: supports PUC binary32 and binary64 chunks, LuaJIT `JitInteger` / `luajit_dualnum` profiles, debug line/source resolution (`LuaModule::debug_info`, `source_location`), and resumable single-instruction lifting via `lift_cursor`.
- **Runtime boundaries**: object, table, metamethod, call, and coroutine operations emit typed `lua.runtime.*` opaque service descriptors that embeddings or the optional `runtime` adapter satisfy.

## Verification and regeneration

```bash
cargo test -p archsem-lua
cargo test -p archsem-lua --features runtime
```

For full documentation and Asem regeneration commands, see the
[Architectura repository](https://github.com/valeria-org/architectura).

## License

Licensed under the MIT License.
