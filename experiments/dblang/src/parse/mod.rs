use std::fmt;

use crate::ir::Loc;

pub mod chunker;
#[cfg(test)]
mod golden;
pub mod lexer;
pub mod literal;
pub mod loader;
pub mod parser;

/// Whether `c` is a UTF-8 continuation byte, i.e. not the first byte of a
/// character. Used to count columns in characters rather than bytes.
fn is_utf8_continuation(c: u8) -> bool {
    c & 0xC0 == 0x80
}

/// An error encountered while parsing.
#[derive(Clone, Debug)]
pub struct ParseError {
    pub loc: Loc,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ParseError {}

type ParseResult<T> = Result<T, ParseError>;
