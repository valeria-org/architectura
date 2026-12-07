const SOURCE_NAME: &str = "system_barriers.asem";

pub fn compile() -> architectura_lang::CompiledUnit {
    let loader = architectura_lang::FileLoader::new(
        SOURCE_NAME,
        std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../architectura/semantics/arm64/system_barriers.asem"
        )),
    );
    architectura_lang::compile_with_loader(
        SOURCE_NAME,
        include_str!("../../../architectura/semantics/arm64/system_barriers.asem"),
        &architectura_lang::RegisterEnv::new(),
        &loader,
    )
    .unwrap_or_else(|d| panic!("{}", d.render()))
}
