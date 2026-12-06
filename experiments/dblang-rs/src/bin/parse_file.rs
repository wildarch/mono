//! Parses a single self-contained source file into IR

use dblang::{
    ir::Program,
    parse::{chunker::chunk, lexer::lex, parser::parse_decl},
};

fn main() {
    // Path to the file
    let path = std::env::args_os().skip(1).next().expect("missing path");

    let mut program = Program::new();
    let path_str = path.to_string_lossy();
    let source_file = program.add_source_file(&path_str);

    // Read file
    let content = std::fs::read_to_string(path);
    if let Err(e) = content {
        eprintln!("cannot read source file: {}", e);
        std::process::exit(1);
    }
    let content = content.unwrap();

    // Chunk it
    let mut chunks = Vec::new();
    chunk(&content, source_file, &mut chunks);

    // Lex it
    // The first chunk is the file header (imports), which is not a definition.
    for chunk in chunks.into_iter().skip(1) {
        // Lex
        let mut tokens = Vec::new();
        if let Err(e) = lex(chunk.text, source_file, chunk.loc.start, &mut tokens) {
            eprintln!("failed to lex: {}", e);
            std::process::exit(1);
        }

        if let Err(e) = parse_decl(&mut program, &tokens) {
            eprintln!("failed to parse: {}", e);
            std::process::exit(1);
        }
    }

    println!("program: {:?}", program);
}
