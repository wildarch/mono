use crate::ast::{
    IStr,
    def::Def,
    intern::StringInterner,
    lexer::{LexError, Token},
    r#type::ComplexTypeStorage,
};

pub struct ParseContext {
    pub strings: StringInterner,
    pub type_storage: ComplexTypeStorage,
}

// TODO: Make ParseResult/ParseError at crate::ast level and use in lexer and parser
type ParseError = LexError;
type ParseResult<T> = Result<T, ParseError>;

impl ParseContext {
    // Parse a single definition.
    // tokens must start with `TokenKind::Def`
    pub fn parse_def(&mut self, source_file: IStr, tokens: &[Token]) -> ParseResult<Def> {
        // Errors we check for at parse time:
        // - Duplicate struct fields/enum alternatives
        // - Duplicate parameters in a function type/def
        // - Definitions with a two-part name that are not functions
        // other checks are deferred until after parsing
        unimplemented!()
    }
}
