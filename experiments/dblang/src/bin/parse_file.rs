//! Parses a single self-contained source file into IR

use dblang::{
    ir::{DefRef, Program},
    parse::{
        chunker::chunk,
        lexer::{Token, lex},
        parser::{parse_decl, parse_def},
    },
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

    struct Reparse<'a> {
        tokens: Vec<Token<'a>>,
        defref: DefRef,
    }
    let mut need_reparse = Vec::new();

    // Lex and parse declarations
    // The first chunk is the file header (imports), which is not a definition.
    for chunk in chunks.into_iter().skip(1) {
        // Lex
        let mut tokens = Vec::new();
        if let Err(e) = lex(chunk.text, source_file, chunk.loc.start, &mut tokens) {
            eprintln!("failed to lex: {}", e);
            std::process::exit(1);
        }

        // Parse declarations
        match parse_decl(&mut program, &tokens) {
            Ok(defref) => {
                need_reparse.push(Reparse { tokens, defref });
            }
            Err(e) => {
                eprintln!("failed to parse: {}", e);
                std::process::exit(1);
            }
        }
    }

    for rep in need_reparse {
        if let Err(e) = parse_def(&mut program, &rep.tokens, rep.defref) {
            eprintln!("failed to parse: {}", e);
            std::process::exit(1);
        }
    }

    println!("program: {:?}", program);
}
