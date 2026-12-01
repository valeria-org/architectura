fn main() {
    let path = "semantics/arm64/fp_minmax_reduce.asem";
    let source = include_str!("../../semantics/arm64/fp_minmax_reduce.asem");
    let unit = archsem_lang::compile_with_loader(
        path,
        source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            path,
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../semantics/arm64/fp_minmax_reduce.asem"
            )),
        ),
    )
    .unwrap_or_else(|d| panic!("{}", d.render()));
    print!(
        "{}",
        archsem_lang::emit::render_module(path, &unit).unwrap()
    );
}
