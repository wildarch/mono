//! Loads a source file and everything that it imports.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use crate::{
    ir::{DefRef, InFilePos, Loc, Program, SourceFileRef},
    parse::{
        ParseError, ParseResult,
        chunker::chunk,
        lexer::{Token, lex},
        parser::{Import, parse_decl, parse_imports},
    },
};

const EXTENSION: &str = "dblang";

/// The contents of a source file. Tokens borrow from this.
#[derive(Debug)]
pub struct LoadedFile {
    pub source_file: SourceFileRef,
    pub content: String,
}

/// A definition of which only the declaration has been parsed.
#[derive(Debug)]
pub struct ParsedDecl<'a> {
    pub tokens: Vec<Token<'a>>,
    pub defref: DefRef,
}

/// Loads the file `main`, and all files that it imports, directly or indirectly.
///
/// Import paths are relative to the project root `root`.
/// Every file comes after the files that it imports.
/// The source files and their imports are added to `program`, but no definitions.
pub fn load_files(program: &mut Program, root: &Path, main: &Path) -> ParseResult<Vec<LoadedFile>> {
    let mut loader = Loader {
        program,
        root,
        by_path: HashMap::new(),
        in_progress: Vec::new(),
        loaded: Vec::new(),
    };
    loader.load(main, None)?;
    Ok(loader.loaded)
}

/// Parses the declarations in `files`, which must be ordered as in `load_files`.
pub fn parse_decls<'a>(
    program: &mut Program,
    files: &'a [LoadedFile],
) -> ParseResult<Vec<ParsedDecl<'a>>> {
    let mut decls = Vec::new();
    for file in files {
        let mut chunks = Vec::new();
        chunk(&file.content, file.source_file, &mut chunks);
        // The first chunk is the header, which was parsed by `load_files`.
        for chunk in chunks.iter().skip(1) {
            let mut tokens = Vec::new();
            lex(chunk.text, file.source_file, chunk.loc.start, &mut tokens)?;
            let defref = parse_decl(program, &tokens)?;
            decls.push(ParsedDecl { tokens, defref });
        }
    }
    Ok(decls)
}

struct Loader<'p> {
    program: &'p mut Program,
    root: &'p Path,
    /// All files seen so far, by canonical path, so that no file is loaded twice.
    by_path: HashMap<PathBuf, SourceFileRef>,
    /// The chain of imports that leads to the current file.
    in_progress: Vec<SourceFileRef>,
    /// Files of which all imports are loaded.
    loaded: Vec<LoadedFile>,
}

impl Loader<'_> {
    /// Loads the file at `path` and its imports, unless it is already loaded.
    /// `import_loc` is the location of the import, or `None` for the main file.
    fn load(&mut self, path: &Path, import_loc: Option<Loc>) -> ParseResult<SourceFileRef> {
        let canonical = path.canonicalize();
        if let Ok(canonical) = &canonical
            && let Some(&source_file) = self.by_path.get(canonical)
        {
            self.check_cycle(source_file, import_loc)?;
            return Ok(source_file);
        }

        let source_file = self.program.add_source_file(&path.to_string_lossy());
        let read_error = |e: std::io::Error| ParseError {
            loc: import_loc.unwrap_or(Loc {
                source_file,
                start: InFilePos::unknown(),
                end: InFilePos::unknown(),
            }),
            message: format!("cannot read source file '{}': {e}", path.display()),
        };
        let canonical = canonical.map_err(read_error)?;
        let content = fs::read_to_string(path).map_err(read_error)?;
        self.by_path.insert(canonical, source_file);

        self.in_progress.push(source_file);
        for import in read_header(&content, source_file)? {
            let path = self.root.join(format!("{}.{EXTENSION}", import.path));
            let imported = self.load(&path, Some(import.loc))?;
            self.program
                .add_import(source_file, import.name(), imported);
        }
        self.in_progress.pop();

        self.loaded.push(LoadedFile {
            source_file,
            content,
        });
        Ok(source_file)
    }

    /// Returns an error if importing `source_file` from the current file creates a cycle.
    fn check_cycle(&self, source_file: SourceFileRef, import_loc: Option<Loc>) -> ParseResult<()> {
        let Some(start) = self.in_progress.iter().position(|&f| f == source_file) else {
            return Ok(());
        };
        let cycle: Vec<&str> = self.in_progress[start..]
            .iter()
            .chain([&source_file])
            .map(|&f| self.program.filename(f))
            .collect();
        Err(ParseError {
            loc: import_loc.expect("the main file is loaded first"),
            message: format!("import cycle: {}", cycle.join(" -> ")),
        })
    }
}

fn read_header(content: &str, source_file: SourceFileRef) -> ParseResult<Vec<Import>> {
    let mut chunks = Vec::new();
    chunk(content, source_file, &mut chunks);
    // An empty file has no chunks.
    let Some(header) = chunks.first() else {
        return Ok(Vec::new());
    };
    let mut tokens = Vec::new();
    lex(header.text, source_file, header.loc.start, &mut tokens)?;
    parse_imports(&tokens)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::ir::{DefKind, StorageType, Type};

    /// A project directory that is removed when dropped.
    struct Project {
        root: PathBuf,
    }

    impl Project {
        fn new(files: &[(&str, &str)]) -> Project {
            static NEXT_ID: AtomicU32 = AtomicU32::new(0);
            let root = std::env::temp_dir().join(format!(
                "dblang-loader-test-{}-{}",
                std::process::id(),
                NEXT_ID.fetch_add(1, Ordering::Relaxed)
            ));
            for (path, content) in files {
                let path = root.join(path);
                fs::create_dir_all(path.parent().unwrap()).unwrap();
                fs::write(path, content).unwrap();
            }
            Project { root }
        }
    }

    impl Drop for Project {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    /// Parses the declarations of `main.dblang` and its imports.
    /// Errors are formatted as `file:line:column: message`, relative to the root.
    fn parse(files: &[(&str, &str)]) -> Result<Program, String> {
        let project = Project::new(files);
        let mut program = Program::new();
        let main = project.root.join("main.dblang");
        let result = load_files(&mut program, &project.root, &main)
            .and_then(|files| parse_decls(&mut program, &files).map(|_| ()));
        match result {
            Ok(()) => Ok(program),
            Err(e) => {
                let message = format!("{}: {e}", program.format_loc(&e.loc));
                let root = format!("{}/", project.root.display());
                Err(message.replace(&root, ""))
            }
        }
    }

    fn parse_err(files: &[(&str, &str)]) -> String {
        parse(files).unwrap_err()
    }

    /// Finds a definition by the end of its filename and its name.
    fn find(program: &Program, file: &str, name: &str) -> DefRef {
        let source_file = program
            .defs()
            .map(|d| d.source_file)
            .find(|&f| program.filename(f).ends_with(file))
            .unwrap();
        program.lookup_def(source_file, name).unwrap()
    }

    fn alias(program: &Program, name: &str) -> Type {
        match &program.def(find(program, "main.dblang", name)).kind {
            DefKind::Alias(a) => a.aliased.clone(),
            _ => panic!("expected alias"),
        }
    }

    #[test]
    fn imported_types() {
        let program = parse(&[
            ("a/b/c.dblang", "def T = struct {}\ndef E = enum { A }\n"),
            (
                "main.dblang",
                "// Comment\nimport \"a/b/c\"\n\ndef T = struct { t: c::T }\ndef X = alias c::T\ndef Y = alias T\ndef Z = alias c::E\n",
            ),
        ])
        .unwrap();
        // The same name in two files refers to two definitions.
        let imported = find(&program, "c.dblang", "T");
        let local = find(&program, "main.dblang", "T");
        assert_ne!(imported, local);
        assert_eq!(alias(&program, "X"), Type::for_struct(imported));
        assert_eq!(alias(&program, "Y"), Type::for_struct(local));
        assert_eq!(
            alias(&program, "Z"),
            Type::for_enum(find(&program, "c.dblang", "E"))
        );
        let DefKind::Struct(s) = &program.def(local).kind else {
            panic!("expected struct");
        };
        assert_eq!(
            s.fields[0].field_type,
            StorageType::Value(Type::for_struct(imported))
        );
    }

    #[test]
    fn imports_are_not_transitive() {
        let c = ("c.dblang", "def T = struct {}\n");
        let b = ("b.dblang", "import \"c\"\ndef U = alias c::T\n");
        for path in ["b::c::T", "c::T", "T"] {
            let main = format!("import \"b\"\ndef X = alias {path}\n");
            assert_eq!(
                parse_err(&[c, b, ("main.dblang", &main)]),
                format!("main.dblang:2:15: unknown type '{path}'")
            );
        }

        // An alias is visible, even if the file of its type is not imported.
        let program =
            parse(&[c, b, ("main.dblang", "import \"b\"\ndef X = alias b::U\n")]).unwrap();
        assert_eq!(
            alias(&program, "X"),
            Type::for_struct(find(&program, "c.dblang", "T"))
        );
    }

    #[test]
    fn diamond_import() {
        let program = parse(&[
            ("d.dblang", "def T = struct {}\n"),
            ("b.dblang", "import \"d\"\ndef T = alias d::T\n"),
            ("c.dblang", "import \"d\"\ndef T = alias d::T\n"),
            (
                "main.dblang",
                "import \"b\" import \"c\"\ndef X = alias b::T\ndef Y = alias c::T\n",
            ),
        ])
        .unwrap();
        assert_eq!(alias(&program, "X"), alias(&program, "Y"));
        // d is only loaded once.
        assert_eq!(program.defs().count(), 5);
    }

    #[test]
    fn cycles() {
        assert_eq!(
            parse_err(&[("main.dblang", "import \"main\"\n")]),
            "main.dblang:1:8: import cycle: main.dblang -> main.dblang"
        );
        assert_eq!(
            parse_err(&[
                ("main.dblang", "import \"a\"\n"),
                ("a.dblang", "import \"b\"\n"),
                ("b.dblang", "\nimport \"a\"\n"),
            ]),
            "b.dblang:2:8: import cycle: a.dblang -> b.dblang -> a.dblang"
        );
    }

    #[test]
    fn name_conflicts() {
        let c = ("a/c.dblang", "def T = struct {}\n");
        let c2 = ("b/c.dblang", "");
        assert_eq!(
            parse_err(&[c, c2, ("main.dblang", "import \"a/c\"\nimport \"b/c\"\n")]),
            "main.dblang:2:8: duplicate import with name 'c'"
        );
        assert_eq!(
            parse_err(&[c, ("main.dblang", "import \"a/c\"\ndef c = struct {}\n")]),
            "main.dblang:2:5: 'c' is already the name of an import"
        );
        assert_eq!(
            parse_err(&[c, ("main.dblang", "import \"a/c\"\ndef c::f = func() {}\n")]),
            "main.dblang:2:5: cannot define member function 'c::f', because 'c' is an import"
        );
        // Member functions only conflict within a file, and `S::c` is not named `c`.
        parse(&[
            ("a/c.dblang", "def S::x = func() {}\n"),
            (
                "main.dblang",
                "import \"a/c\"\ndef S = struct { x: i32 }\ndef S::c = func() {}\n",
            ),
        ])
        .unwrap();
    }

    #[test]
    fn invalid_headers() {
        for path in [
            "", "/a", "a/", "a//b", "../a", "./a", "my-lib", "a.dblang", "a/struct", "1a", "a\\\\b",
        ] {
            let main = format!("import \"{path}\"\n");
            assert_eq!(
                parse_err(&[("main.dblang", &main)]),
                format!(
                    "main.dblang:1:8: invalid import path '{path}', it must consist of identifiers separated by '/'"
                )
            );
        }
        assert_eq!(
            parse_err(&[("main.dblang", "import a\n")]),
            "main.dblang:1:8: expected import path, found IDENT"
        );
        assert_eq!(
            parse_err(&[("main.dblang", "import\n")]),
            "main.dblang:1:1: expected import path"
        );
        assert_eq!(
            parse_err(&[("main.dblang", "x\n")]),
            "main.dblang:1:1: expected IMPORT or a definition, found IDENT"
        );
    }

    #[test]
    fn missing_files() {
        assert!(
            parse_err(&[("main.dblang", "import \"a/b\"\n")])
                .starts_with("main.dblang:1:8: cannot read source file 'a/b.dblang': ")
        );
        assert!(
            parse_err(&[("other.dblang", "")])
                .starts_with("main.dblang: cannot read source file 'main.dblang': ")
        );
    }

    #[test]
    fn empty_files() {
        let program = parse(&[("a.dblang", ""), ("main.dblang", "import \"a\"\n")]).unwrap();
        assert_eq!(program.defs().count(), 0);
    }
}
