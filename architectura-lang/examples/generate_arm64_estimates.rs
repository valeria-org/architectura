//! Generate ARM64 estimate programs from their Asem source.
fn main() {
    let path = "architectura/semantics/arm64/fp_estimates.asem";
    let source = include_str!("../../architectura/semantics/arm64/fp_estimates.asem");
    let unit = architectura_lang::compile_with_loader(
        path,
        source,
        &architectura_lang::RegisterEnv::new(),
        &architectura_lang::FileLoader::new(
            path,
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../architectura/semantics/arm64/fp_estimates.asem"
            )),
        ),
    )
    .unwrap_or_else(|d| panic!("{}", d.render()));
    print!(
        "{}",
        architectura_lang::emit::render_module(path, &unit).unwrap()
    );
}
