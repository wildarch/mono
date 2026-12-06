// TODO

use crate::{
    ir::{DefRef, Program},
    parse::{ParseResult, lexer::Token},
};

/// Parses a definition at the declaration level.
///
/// This does not parse function bodies or const value expressions, but otherwise parses definitions fully.
/// It relies on all types being declared before their first use in the source.
/// Types referred before use are rejected as 'unknown type'
pub fn parse_decl<'a>(program: &mut Program, tokens: &[Token<'a>]) -> ParseResult<DefRef> {
    // Parses the definition, stores it in defs, and adds it to name_to_def so following defs can refer to it.
    unimplemented!()
}
