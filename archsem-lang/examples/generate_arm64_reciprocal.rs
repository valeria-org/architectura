//! Generate the built-in ARM64 reciprocal programs from their Asem source.
fn main() {
    let path = "archsem-arm64/semantics/fp_reciprocal.asem";
    let source = include_str!("../../archsem-arm64/semantics/fp_reciprocal.asem");
    let unit = archsem_lang::compile_with_loader(
        path,
        source,
        &archsem_lang::RegisterEnv::new(),
        &archsem_lang::FileLoader::new(
            path,
            std::path::Path::new(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../archsem-arm64/semantics/fp_reciprocal.asem"
            )),
        ),
    )
    .unwrap_or_else(|d| panic!("{}", d.render()));
    print!(
        "{}",
        archsem_lang::emit::render_module(path, &unit).unwrap()
    );
}
