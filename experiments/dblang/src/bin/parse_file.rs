//! Parses a source file and its imports into IR

use std::{ffi::OsString, path::PathBuf};

use dblang::{
    ir::Program,
    parse::{
        ParseError,
        loader::{load_files, parse_decls},
        parser::parse_def,
    },
};

const USAGE: &str = "usage: parse_file [--root <project root>] <file>";

struct Args {
    /// Import paths are relative to this directory. Empty is the working directory.
    root: PathBuf,
    file: PathBuf,
}

fn parse_args(mut args: impl Iterator<Item = OsString>) -> Option<Args> {
    let mut root = None;
    let mut file = None;
    while let Some(arg) = args.next() {
        let previous = if arg == "--root" {
            root.replace(PathBuf::from(args.next()?))
        } else {
            file.replace(PathBuf::from(arg))
        };
        if previous.is_some() {
            // Given twice.
            return None;
        }
    }
    Some(Args {
        root: root.unwrap_or_default(),
        file: file?,
    })
}

fn parse(program: &mut Program, args: &Args) -> Result<(), ParseError> {
    let files = load_files(program, &args.root, &args.file)?;
    // Function bodies and other expressions can refer to any definition, so
    // they are only parsed once all declarations are known.
    for decl in parse_decls(program, &files)? {
        parse_def(program, &decl.tokens, decl.defref)?;
    }
    Ok(())
}

fn main() {
    let Some(args) = parse_args(std::env::args_os().skip(1)) else {
        eprintln!("{USAGE}");
        std::process::exit(2);
    };

    let mut program = Program::new();
    if let Err(e) = parse(&mut program, &args) {
        eprintln!("{}: {e}", program.format_loc(&e.loc));
        std::process::exit(1);
    }

    println!("program: {:?}", program);
}
