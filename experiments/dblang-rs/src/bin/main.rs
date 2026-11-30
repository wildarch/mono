use std::path::PathBuf;

use dblang::ir::{Program, SourceFileRef};
use dblang::parse::ParseError;
use dblang::parse::chunker::{Chunk, Chunker};
use rayon::prelude::*;

/// Result of reading and chunking a single source file.
struct ChunkedFile {
    path: PathBuf,
    /// Everything before the first definition.
    header: Chunk<'static>,
    /// Definition chunks, in source order.
    defs: Vec<Chunk<'static>>,
    /// Global ID of `defs[0]`; `defs[i]` has ID `first_def_id + i`.
    first_def_id: u32,
    errors: Vec<ParseError>,
}

/// Reads the file at `path` and splits it into chunks.
fn read_and_chunk(
    path: PathBuf,
    source_file: SourceFileRef,
) -> Result<ChunkedFile, (PathBuf, std::io::Error)> {
    // 2. Read file contents to a string. Sources stay alive for the whole
    // compilation, so leak them to let chunks borrow from them freely.
    let source: &'static str = match std::fs::read_to_string(&path) {
        Ok(source) => source.leak(),
        Err(err) => return Err((path, err)),
    };

    // 3. Chunk.
    let mut chunker = Chunker::new(source, source_file);
    let header = chunker
        .next_chunk()
        .expect("header chunk never fails")
        .expect("header chunk is always present");
    let mut defs = Vec::new();
    let mut errors = Vec::new();
    while let Some(chunk) = chunker.next_chunk().transpose() {
        match chunk {
            Ok(chunk) => defs.push(chunk),
            Err(err) => errors.push(err),
        }
    }
    Ok(ChunkedFile {
        path,
        header,
        defs,
        first_def_id: 0, // Assigned once all files are chunked.
        errors,
    })
}

fn main() {
    // 1. Get all file paths from argv
    let mut paths = Vec::new();
    for arg in std::env::args_os().skip(1) {
        paths.push(PathBuf::from(arg));
    }

    let mut program = Program::new();
    let inputs: Vec<_> = paths
        .into_iter()
        .map(|path| {
            let source_file = program.add_source_file(&path.to_string_lossy());
            (path, source_file)
        })
        .collect();

    // In parallel:
    // 2. Read file contents to strings
    // 3. Chunk
    // The results keep the order of the command line arguments.
    let results: Vec<_> = inputs
        .into_par_iter()
        .map(|(path, source_file)| read_and_chunk(path, source_file))
        .collect();

    let mut files = Vec::new();
    let mut failed = false;
    for result in results {
        match result {
            Ok(file) => {
                for err in &file.errors {
                    let pos = err.loc.start;
                    eprintln!(
                        "{}:{}:{}: error: {}",
                        file.path.display(),
                        pos.line,
                        pos.column,
                        err.message
                    );
                    failed = true;
                }
                files.push(file);
            }
            Err((path, err)) => {
                eprintln!("{}: error: {err}", path.display());
                failed = true;
            }
        }
    }
    if failed {
        std::process::exit(1);
    }

    // Assign a global ID to each def, numbering them in command line and
    // source order so that IDs are the same on every run.
    let mut next_def_id = 0u32;
    for file in &mut files {
        file.first_def_id = next_def_id;
        next_def_id += file.defs.len() as u32;
    }

    // 4. Build def name to ID map
    // 5. Lex and parse chunks
    let _ = files;
}
