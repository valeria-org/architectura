use archsem_lang::build_support::{NamingMode, SemanticsBuild};

fn main() {
    SemanticsBuild::new("semantics")
        .output_naming(NamingMode::StemOnly)
        .compile_to_out_dir();
}
