use crate::ir::{InFilePos, Loc, SourceFileRef};
use crate::parse::lexer::{is_identifier_continue, is_identifier_start};
use crate::parse::{ParseError, is_utf8_continuation};

#[derive(Clone, Copy, Debug)]
pub struct Chunk<'a> {
    /// The whole chunk, including the "def <name> =" prefix of a definition.
    pub loc: Loc,
    /// Name of the definition, i.e. the identifier following "def". Empty for
    /// the header chunk.
    pub name: &'a str,
    /// For a definition, everything following the "=". For the header chunk,
    /// the whole header.
    pub text: &'a str,
    /// Position of the first character of `text`, for lexing it.
    pub text_start: InFilePos,
}

/// Splits a file into individual top-level definitions.
///
/// The first chunk (always present) contains the file header, that is
/// everything before the first definition.
///
/// Every definition starts with the keyword "def", which must be at the start
/// of a line, followed by the name of the definition and "=". Only spaces and
/// tabs may separate these.
pub struct Chunker<'a> {
    source: &'a str,
    source_file: SourceFileRef,
    /// Offset and position of the start of the next chunk.
    offset: usize,
    pos: InFilePos,
    /// Whether the header chunk has been returned.
    header_done: bool,
}

impl<'a> Chunker<'a> {
    pub fn new(source: &'a str, source_file: SourceFileRef) -> Self {
        Chunker {
            source,
            source_file,
            offset: 0,
            pos: InFilePos::start_of_file(),
            header_done: false,
        }
    }

    /// Returns the next chunk, or `None` once the whole file has been chunked.
    ///
    /// Returns an error for a definition that is not of the form
    /// "def <name> =". The malformed definition is skipped, so the next call
    /// continues with the definition after it.
    pub fn next_chunk(&mut self) -> Result<Option<Chunk<'a>>, ParseError> {
        let start_offset = self.offset;
        let start = self.pos;

        if !self.header_done {
            self.header_done = true;
            // If the file starts with a definition, the header is empty.
            if !self.source.starts_with("def ") {
                self.advance_to_next_def();
            }
            return Ok(Some(Chunk {
                loc: self.loc(start, self.pos),
                name: "",
                text: &self.source[start_offset..self.offset],
                text_start: start,
            }));
        }

        if start_offset == self.source.len() {
            return Ok(None);
        }

        // The current offset is at a "def". Find where the definition ends
        // first, so that we skip it even if it turns out to be malformed.
        self.advance_to_next_def();
        let loc = self.loc(start, self.pos);
        let chunk = &self.source[start_offset..self.offset];

        // Parse "def <name> =". Everything up to the "=" is ASCII, so columns
        // advance by one per byte.
        let bytes = chunk.as_bytes();
        let skip_blanks = |mut i: usize| {
            while bytes.get(i).is_some_and(|&c| c == b' ' || c == b'\t') {
                i += 1;
            }
            i
        };
        let pos_at = |i: usize| InFilePos {
            line: start.line,
            column: start.column + i,
        };

        let name_start = skip_blanks("def".len());
        if !bytes
            .get(name_start)
            .is_some_and(|&c| is_identifier_start(c))
        {
            return Err(self.error(pos_at(name_start), "expected a name after 'def'"));
        }
        let mut name_end = name_start + 1;
        while bytes
            .get(name_end)
            .is_some_and(|&c| is_identifier_continue(c))
        {
            name_end += 1;
        }
        let name = &chunk[name_start..name_end];

        let eq = skip_blanks(name_end);
        if bytes.get(eq) != Some(&b'=') {
            return Err(self.error(
                pos_at(eq),
                format!("expected '=' after the name of definition '{name}'"),
            ));
        }

        Ok(Some(Chunk {
            loc,
            name,
            text: &chunk[eq + 1..],
            text_start: pos_at(eq + 1),
        }))
    }

    /// Advances to the start of the next line beginning with "def ", or to
    /// the end of the file.
    fn advance_to_next_def(&mut self) {
        let bytes = self.source.as_bytes();
        while self.offset < bytes.len() {
            let cur = bytes[self.offset];
            self.offset += 1;
            if cur != b'\n' {
                // Columns count characters: skip UTF-8 continuation bytes.
                if !is_utf8_continuation(cur) {
                    self.pos.column += 1;
                }
                continue;
            }

            self.pos.line += 1;
            self.pos.column = 1;
            if bytes[self.offset..].starts_with(b"def ") {
                return;
            }
        }
    }

    fn loc(&self, start: InFilePos, end: InFilePos) -> Loc {
        Loc {
            source_file: self.source_file,
            start,
            end,
        }
    }

    /// An error pointing at the character at `pos`.
    fn error(&self, pos: InFilePos, message: impl Into<String>) -> ParseError {
        let end = InFilePos {
            line: pos.line,
            column: pos.column + 1,
        };
        ParseError {
            loc: self.loc(pos, end),
            message: message.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Program;
    use crate::parse::golden::{fmt_loc, run_golden};

    const TESTS_PATH: &str = "experiments/dblang/parse/Chunker.test";

    fn chunk_all(input: &str) -> Vec<Result<Chunk<'_>, ParseError>> {
        let mut program = Program::new();
        let file = program.add_source_file(TESTS_PATH);
        let mut chunker = Chunker::new(input, file);
        let mut chunks = Vec::new();
        while let Some(chunk) = chunker.next_chunk().transpose() {
            chunks.push(chunk);
        }
        chunks
    }

    fn run(input: &str) -> String {
        let mut out = String::new();
        for chunk in chunk_all(input) {
            match chunk {
                Ok(chunk) if chunk.name.is_empty() => {
                    out += &format!("{}:\n{}\n", fmt_loc(TESTS_PATH, &chunk.loc), chunk.text);
                }
                Ok(chunk) => {
                    out += &format!(
                        "{} ({}, text at {}:{}):\n{}\n",
                        fmt_loc(TESTS_PATH, &chunk.loc),
                        chunk.name,
                        chunk.text_start.line,
                        chunk.text_start.column,
                        chunk.text
                    );
                }
                Err(err) => {
                    out += &format!(
                        "{}: error: {}\n\n",
                        fmt_loc(TESTS_PATH, &err.loc),
                        err.message
                    );
                }
            }
        }
        out
    }

    /// Runs the golden tests in `chunker.test`.
    #[test]
    fn golden() {
        run_golden("chunker", include_str!("chunker.test"), run);
    }

    /// Columns count characters, not bytes. Golden test inputs always end in
    /// a newline, so the final column is only observable here.
    #[test]
    fn columns_count_chars() {
        let chunks = chunk_all("def A = \"é€😀\"");
        let end = chunks.last().unwrap().as_ref().unwrap().loc.end;
        assert_eq!((end.line, end.column), (1, 14));
    }

    /// An empty file still has a (empty) header chunk.
    #[test]
    fn empty_file() {
        let chunks = chunk_all("");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].as_ref().unwrap().text, "");
    }
}
