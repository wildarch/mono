//! Splits source text into tokens, one at a time.

use std::fmt;

use crate::ast::{IStr, Loc, intern::StringInterner};

macro_rules! token_kinds {
    (
        other { $($(#[$attr:meta])* $kind:ident => $name:literal,)* }
        keywords { $($kw:ident => $kw_name:literal, $kw_str:literal,)* }
    ) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum TokenKind {
            $($(#[$attr])* $kind,)*
            $($kw,)*
        }

        impl TokenKind {
            /// Name of the token kind, as used in debug and test output.
            pub fn name(self) -> &'static str {
                match self {
                    $(TokenKind::$kind => $name,)*
                    $(TokenKind::$kw => $kw_name,)*
                }
            }

            /// The keyword token kind for `s`, if `s` is a keyword.
            pub fn keyword(s: &str) -> Option<TokenKind> {
                match s {
                    $($kw_str => Some(TokenKind::$kw),)*
                    _ => None,
                }
            }
        }
    };
}

token_kinds! {
    other {
        /// The end of the input.
        Eof => "EOF",
        Ident => "IDENT",
        Int => "INT",
        Float => "FLOAT",
        String => "STRING",
        Char => "CHAR",
        // Punctuation
        LParen => "LPAREN",         // (
        RParen => "RPAREN",         // )
        LBrace => "LBRACE",         // {
        RBrace => "RBRACE",         // }
        LSBracket => "LSBRACKET",   // [
        RSBracket => "RSBRACKET",   // ]
        LAngle => "LANGLE",         // <
        RAngle => "RANGLE",         // >
        Colon => "COLON",           // :
        DColon => "DCOLON",         // ::
        Comma => "COMMA",           // ,
        Dot => "DOT",               // .
        Semi => "SEMI",             // ;
        // Operators
        Plus => "PLUS",             // +
        Minus => "MINUS",           // -
        Asterisk => "ASTERISK",     // *
        Slash => "SLASH",           // /
        Percent => "PERCENT",       // %
        Exclamation => "EXCLAMATION", // !
        Tilde => "TILDE",           // ~
        Ampersand => "AMPERSAND",   // &
        Pipe => "PIPE",             // |
        Caret => "CARET",           // ^
        QMark => "QMARK",           // ?
        Arrow => "ARROW",           // ->
        DPlus => "DPLUS",           // ++
        DMinus => "DMINUS",         // --
        DAmpersand => "DAMPERSAND", // &&
        DPipe => "DPIPE",           // ||
        Equal => "EQUAL",           // ==
        NotEqual => "NOT_EQUAL",    // !=
        Leq => "LEQ",               // <=
        Geq => "GEQ",               // >=
        LShift => "LSHIFT",         // <<
        RShift => "RSHIFT",         // >>
        // Assignment
        Assign => "ASSIGN",                    // =
        AsteriskAssign => "ASTERISK_ASSIGN",   // *=
        SlashAssign => "SLASH_ASSIGN",         // /=
        PercentAssign => "PERCENT_ASSIGN",     // %=
        PlusAssign => "PLUS_ASSIGN",           // +=
        MinusAssign => "MINUS_ASSIGN",         // -=
        LShiftAssign => "LSHIFT_ASSIGN",       // <<=
        RShiftAssign => "RSHIFT_ASSIGN",       // >>=
        AmpersandAssign => "AMPERSAND_ASSIGN", // &=
        CaretAssign => "CARET_ASSIGN",         // ^=
        PipeAssign => "PIPE_ASSIGN",           // |=
    }
    keywords {
        Alias => "ALIAS", "alias",
        Alignof => "ALIGNOF", "alignof",
        Bool => "BOOL", "bool",
        Break => "BREAK", "break",
        Case => "CASE", "case",
        Cast => "CAST", "cast",
        Const => "CONST", "const",
        Continue => "CONTINUE", "continue",
        Def => "DEF", "def",
        Default => "DEFAULT", "default",
        Do => "DO", "do",
        Else => "ELSE", "else",
        Enum => "ENUM", "enum",
        F32 => "F32", "f32",
        F64 => "F64", "f64",
        False => "FALSE", "false",
        For => "FOR", "for",
        Func => "FUNC", "func",
        Global => "GLOBAL", "global",
        I8 => "I8", "i8",
        I16 => "I16", "i16",
        I32 => "I32", "i32",
        I64 => "I64", "i64",
        I128 => "I128", "i128",
        If => "IF", "if",
        Import => "IMPORT", "import",
        Isize => "ISIZE", "isize",
        Let => "LET", "let",
        Null => "NULL", "null",
        Return => "RETURN", "return",
        Sizeof => "SIZEOF", "sizeof",
        Struct => "STRUCT", "struct",
        Switch => "SWITCH", "switch",
        True => "TRUE", "true",
        U8 => "U8", "u8",
        U16 => "U16", "u16",
        U32 => "U32", "u32",
        U64 => "U64", "u64",
        U128 => "U128", "u128",
        Usize => "USIZE", "usize",
        Void => "VOID", "void",
        While => "WHILE", "while",
    }
}

impl fmt::Display for TokenKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub loc: Loc,
    pub kind: TokenKind,
    /// The name of an `Ident`, `None` for all other kinds.
    pub name: Option<IStr>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LexError {
    pub loc: Loc,
    pub message: String,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LexError {}

type LexResult<T> = Result<T, LexError>;

fn is_alpha(c: u8) -> bool {
    c.is_ascii_alphabetic()
}
fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}
fn is_hex(c: u8) -> bool {
    c.is_ascii_hexdigit()
}
fn is_binary(c: u8) -> bool {
    c == b'0' || c == b'1'
}
fn is_identifier_start(c: u8) -> bool {
    is_alpha(c) || c == b'_'
}
fn is_identifier_continue(c: u8) -> bool {
    is_identifier_start(c) || is_digit(c)
}

/// Prints a character for use in an error message.
fn describe_char(c: u8) -> String {
    if (0x20..0x7F).contains(&c) {
        format!("'{}'", c as char)
    } else {
        format!("byte 0x{c:02X}")
    }
}

const THREE_CHAR_PUNCT: &[(&str, TokenKind)] = &[
    ("<<=", TokenKind::LShiftAssign),
    (">>=", TokenKind::RShiftAssign),
];

const TWO_CHAR_PUNCT: &[(&str, TokenKind)] = &[
    ("::", TokenKind::DColon),
    ("->", TokenKind::Arrow),
    ("++", TokenKind::DPlus),
    ("--", TokenKind::DMinus),
    ("&&", TokenKind::DAmpersand),
    ("||", TokenKind::DPipe),
    ("==", TokenKind::Equal),
    ("!=", TokenKind::NotEqual),
    ("<=", TokenKind::Leq),
    (">=", TokenKind::Geq),
    ("<<", TokenKind::LShift),
    (">>", TokenKind::RShift),
    ("*=", TokenKind::AsteriskAssign),
    ("/=", TokenKind::SlashAssign),
    ("%=", TokenKind::PercentAssign),
    ("+=", TokenKind::PlusAssign),
    ("-=", TokenKind::MinusAssign),
    ("&=", TokenKind::AmpersandAssign),
    ("^=", TokenKind::CaretAssign),
    ("|=", TokenKind::PipeAssign),
];

fn one_char_punct(c: u8) -> Option<TokenKind> {
    Some(match c {
        b'(' => TokenKind::LParen,
        b')' => TokenKind::RParen,
        b'{' => TokenKind::LBrace,
        b'}' => TokenKind::RBrace,
        b'[' => TokenKind::LSBracket,
        b']' => TokenKind::RSBracket,
        b'<' => TokenKind::LAngle,
        b'>' => TokenKind::RAngle,
        b':' => TokenKind::Colon,
        b',' => TokenKind::Comma,
        b'.' => TokenKind::Dot,
        b';' => TokenKind::Semi,
        b'+' => TokenKind::Plus,
        b'-' => TokenKind::Minus,
        b'*' => TokenKind::Asterisk,
        b'/' => TokenKind::Slash,
        b'%' => TokenKind::Percent,
        b'=' => TokenKind::Assign,
        b'!' => TokenKind::Exclamation,
        b'~' => TokenKind::Tilde,
        b'&' => TokenKind::Ampersand,
        b'|' => TokenKind::Pipe,
        b'^' => TokenKind::Caret,
        b'?' => TokenKind::QMark,
        _ => return None,
    })
}

/// Produces the tokens of a source file. Identifiers are interned in `strings`.
pub struct Lexer<'s, 'i> {
    source: &'s str,
    /// Always at a character boundary.
    offset: usize,
    strings: &'i mut StringInterner,
}

impl<'s, 'i> Lexer<'s, 'i> {
    /// `source` must be a whole file, because every `Loc` is relative to its start.
    ///
    /// Panics if `source` is too large for the offsets in a `Loc`.
    pub fn new(source: &'s str, strings: &'i mut StringInterner) -> Self {
        assert!(
            u32::try_from(source.len()).is_ok(),
            "source file is too large"
        );
        Lexer {
            source,
            offset: 0,
            strings,
        }
    }

    pub fn strings(&mut self) -> &mut StringInterner {
        self.strings
    }

    /// The source text of `token`, including the quotes of a string or character literal.
    /// Escape sequences are not decoded.
    pub fn text(&self, token: &Token) -> &'s str {
        &self.source[token.loc.start as usize..token.loc.end as usize]
    }

    /// Returns the next token. At the end of the input this is an empty `Eof` token, also
    /// when called again.
    ///
    /// The input that causes an error is consumed, so the caller can continue after it.
    pub fn next_token(&mut self) -> LexResult<Token> {
        self.eat_whitespace()?;

        let start = self.offset;
        let Some(c) = self.cur() else {
            return Ok(self.token(start, TokenKind::Eof));
        };

        if is_identifier_start(c) {
            return Ok(self.lex_ident());
        } else if is_digit(c) || (c == b'.' && self.lookahead(1).is_some_and(is_digit)) {
            return self.lex_number();
        } else if c == b'\'' {
            return self.lex_char();
        } else if c == b'"' {
            return self.lex_string();
        }

        // Punctuators are matched longest first.
        for &(punct, kind) in THREE_CHAR_PUNCT.iter().chain(TWO_CHAR_PUNCT) {
            if self.starts_with(punct) {
                self.offset += punct.len();
                return Ok(self.token(start, kind));
            }
        }

        self.eat();
        match one_char_punct(c) {
            Some(kind) => Ok(self.token(start, kind)),
            None => self.error(start, format!("unrecognized input: {}", describe_char(c))),
        }
    }

    fn cur(&self) -> Option<u8> {
        self.lookahead(0)
    }

    /// The byte n positions ahead of the current one.
    fn lookahead(&self, n: usize) -> Option<u8> {
        self.source.as_bytes().get(self.offset + n).copied()
    }

    fn starts_with(&self, s: &str) -> bool {
        self.source.as_bytes()[self.offset..].starts_with(s.as_bytes())
    }

    /// Eats a whole character, which can be multiple bytes.
    fn eat(&mut self) {
        debug_assert!(self.cur().is_some());
        self.offset += 1;
        while !self.source.is_char_boundary(self.offset) {
            self.offset += 1;
        }
    }

    fn try_eat(&mut self, c: u8) -> bool {
        if self.cur() == Some(c) {
            self.eat();
            true
        } else {
            false
        }
    }

    fn loc_from(&self, start: usize) -> Loc {
        // `new` checks that all offsets fit.
        Loc {
            start: start as u32,
            end: self.offset as u32,
        }
    }

    fn error<T>(&self, start: usize, message: impl Into<String>) -> LexResult<T> {
        Err(LexError {
            loc: self.loc_from(start),
            message: message.into(),
        })
    }

    fn token(&self, start: usize, kind: TokenKind) -> Token {
        Token {
            loc: self.loc_from(start),
            kind,
            name: None,
        }
    }

    fn eat_whitespace(&mut self) -> LexResult<()> {
        while let Some(c) = self.cur() {
            if matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
                self.eat();
            } else if self.starts_with("//") {
                // line comment
                while self.cur().is_some_and(|c| c != b'\n') {
                    self.eat();
                }
            } else if self.starts_with("/*") {
                /* multi-line comment */
                let start = self.offset;
                self.eat();
                self.eat();
                loop {
                    if self.cur().is_none() {
                        return self.error(start, "unterminated block comment");
                    } else if self.starts_with("*/") {
                        self.eat();
                        self.eat();
                        break;
                    } else {
                        self.eat();
                    }
                }
            } else {
                // No (more) whitespace
                break;
            }
        }

        Ok(())
    }

    fn lex_ident(&mut self) -> Token {
        let start = self.offset;
        while self.cur().is_some_and(is_identifier_continue) {
            self.eat();
        }

        let text = &self.source[start..self.offset];
        match TokenKind::keyword(text) {
            Some(keyword) => self.token(start, keyword),
            None => Token {
                name: Some(self.strings.get_or_intern(text)),
                ..self.token(start, TokenKind::Ident)
            },
        }
    }

    /// Eats a sequence of digits, optionally separated by single underscores.
    /// Returns false if there is no digit at the current position.
    fn eat_digit_seq(&mut self, is_digit_fn: fn(u8) -> bool) -> bool {
        if !self.cur().is_some_and(is_digit_fn) {
            return false;
        }

        self.eat();
        while let Some(c) = self.cur() {
            if is_digit_fn(c) {
                self.eat();
            } else if c == b'_' && self.lookahead(1).is_some_and(is_digit_fn) {
                self.eat(); // the '_'
                self.eat();
            } else {
                break;
            }
        }

        true
    }

    fn lex_number(&mut self) -> LexResult<Token> {
        let start = self.offset;

        let mut kind = TokenKind::Int;
        if self.starts_with("0x") || self.starts_with("0X") {
            // hex notation, e.g. 0xDEADBEEF
            self.eat();
            self.eat();
            if !self.eat_digit_seq(is_hex) {
                return self.error(start, "expected hex digit after '0x'");
            }
        } else if self.starts_with("0b") || self.starts_with("0B") {
            // binary notation, e.g. 0b1010
            self.eat();
            self.eat();
            if !self.eat_digit_seq(is_binary) {
                return self.error(start, "expected binary digit after '0b'");
            }
        } else {
            let has_int_part = self.eat_digit_seq(is_digit);
            if self.try_eat(b'.') {
                // float notation, e.g. 3.14, 1. or .5
                kind = TokenKind::Float;
                let has_frac_part = self.eat_digit_seq(is_digit);
                debug_assert!(has_int_part || has_frac_part);
            }

            if matches!(self.cur(), Some(b'e' | b'E')) {
                // exponent, e.g. 1e9
                kind = TokenKind::Float;
                self.eat();
                if matches!(self.cur(), Some(b'+' | b'-')) {
                    self.eat();
                }

                if !self.eat_digit_seq(is_digit) {
                    return self.error(start, "expected digit in exponent");
                }
            }

            if kind == TokenKind::Int
                && self.source.as_bytes()[start] == b'0'
                && self.offset - start > 1
            {
                return self.error(start, "decimal integer literal cannot start with '0'");
            }
        }

        if let Some(c) = self.cur().filter(|&c| is_identifier_continue(c)) {
            self.eat();
            return self.error(
                start,
                format!("invalid character {} in numeric literal", describe_char(c)),
            );
        }

        Ok(self.token(start, kind))
    }

    fn eat_escape_seq(&mut self) -> LexResult<()> {
        debug_assert_eq!(self.cur(), Some(b'\\'));
        let start = self.offset;
        self.eat();
        let c = match self.cur() {
            // Reported by the caller as unterminated.
            None | Some(b'\n') => return Ok(()),
            Some(c) => c,
        };

        match c {
            b'\'' | b'"' | b'?' | b'\\' | b'a' | b'b' | b'f' | b'n' | b'r' | b't' | b'v' => {
                self.eat();
                Ok(())
            }
            b'x' => {
                self.eat();
                if !self.cur().is_some_and(is_hex) {
                    return self.error(start, "expected hex digit in escape sequence");
                }

                while self.cur().is_some_and(is_hex) {
                    self.eat();
                }

                Ok(())
            }
            _ => {
                self.eat();
                self.error(
                    start,
                    format!("invalid escape sequence: {}", describe_char(c)),
                )
            }
        }
    }

    fn lex_char(&mut self) -> LexResult<Token> {
        debug_assert_eq!(self.cur(), Some(b'\''));
        let start = self.offset;
        self.eat();

        match self.cur() {
            None | Some(b'\n') => {
                return self.error(start, "unterminated character literal");
            }
            Some(b'\'') => {
                self.eat();
                return self.error(start, "empty character literal");
            }
            Some(b'\\') => self.eat_escape_seq()?,
            Some(c) if !c.is_ascii() => {
                self.eat();
                return self.error(start, "non-ASCII character in character literal");
            }
            Some(_) => self.eat(),
        }

        if !self.try_eat(b'\'') {
            if matches!(self.cur(), None | Some(b'\n')) {
                return self.error(start, "unterminated character literal");
            }

            self.eat();
            return self.error(
                start,
                "character literal must contain exactly one character",
            );
        }

        Ok(self.token(start, TokenKind::Char))
    }

    fn lex_string(&mut self) -> LexResult<Token> {
        debug_assert_eq!(self.cur(), Some(b'"'));
        let start = self.offset;
        self.eat();
        loop {
            match self.cur() {
                None | Some(b'\n') => {
                    return self.error(start, "unterminated string literal");
                }
                Some(b'"') => {
                    self.eat();
                    return Ok(self.token(start, TokenKind::String));
                }
                Some(b'\\') => self.eat_escape_seq()?,
                Some(_) => self.eat(),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lexes until the first error or the end of the input, excluding `Eof`.
    fn lex(lexer: &mut Lexer) -> (Vec<Token>, Option<LexError>) {
        let mut tokens = Vec::new();
        loop {
            match lexer.next_token() {
                Ok(t) if t.kind == TokenKind::Eof => return (tokens, None),
                Ok(t) => tokens.push(t),
                Err(e) => return (tokens, Some(e)),
            }
        }
    }

    /// The line and column of a byte offset. Columns count characters.
    fn line_col(source: &str, offset: u32) -> (usize, usize) {
        let before = &source[..offset as usize];
        let line_start = before.rfind('\n').map_or(0, |i| i + 1);
        (
            before.matches('\n').count() + 1,
            before[line_start..].chars().count() + 1,
        )
    }

    fn fmt_loc(source: &str, loc: Loc) -> String {
        let path = "experiments/dblang/parse/Lexer.test";
        let (line, column) = line_col(source, loc.start);
        let (end_line, end_column) = line_col(source, loc.end);
        if line == end_line {
            format!("{path}:{line}:{column}-{end_column}")
        } else {
            format!("{path} lines {line}-{end_line} characters {column}-{end_column}")
        }
    }

    fn run(source: &str) -> String {
        let mut strings = StringInterner::new();
        let mut lexer = Lexer::new(source, &mut strings);
        let (tokens, error) = lex(&mut lexer);
        let mut out = String::new();
        for token in &tokens {
            let mut text = lexer.text(token);
            if matches!(token.kind, TokenKind::String | TokenKind::Char) {
                text = &text[1..text.len() - 1];
            }
            out += &format!("{}: {} '{text}'\n", fmt_loc(source, token.loc), token.kind);
        }
        if let Some(e) = error {
            out += &format!("{}: error: {e}\n", fmt_loc(source, e.loc));
        }
        out
    }

    /// Runs the golden tests of `parse::lexer`, which accepts the same tokens.
    #[test]
    fn golden() {
        let input_end = format!("\n{}\n", "-".repeat(80));
        let case_end = format!("{}\n", "=".repeat(80));
        let mut count = 0;
        for case in include_str!("../parse/lexer.test").split_terminator(&case_end) {
            let (input, expected) = case.split_once(&input_end).expect("missing separator");
            let input = format!("{input}\n");
            assert_eq!(run(&input), expected, "input:\n{input}");
            count += 1;
        }
        assert!(count > 0);
    }

    #[test]
    fn interns_identifiers() {
        let mut strings = StringInterner::new();
        let x = strings.get_or_intern("x");
        let mut lexer = Lexer::new("x let y \"x\" x", &mut strings);
        let (tokens, error) = lex(&mut lexer);
        assert_eq!(error, None);
        let y = lexer.strings().get_or_intern("y");
        let names: Vec<_> = tokens.iter().map(|t| t.name).collect();
        assert_eq!(names, [Some(x), None, Some(y), None, Some(x)]);
        assert_eq!(strings.get(y), "y");
    }

    #[test]
    fn eof() {
        let mut strings = StringInterner::new();
        for (source, end) in [("", 0), ("a // b", 6)] {
            let mut lexer = Lexer::new(source, &mut strings);
            lex(&mut lexer);
            for _ in 0..2 {
                let token = lexer.next_token().unwrap();
                assert_eq!(token.kind, TokenKind::Eof);
                assert_eq!(token.loc, Loc { start: end, end });
            }
        }
    }

    /// Errors span whole characters, and lexing can continue after them.
    #[test]
    fn continue_after_error() {
        for (source, error_end) in [
            ("é x", 2),
            ("@ x", 1),
            ("'é x", 3),
            ("'aé x", 4),
            ("\"\\é x", 4),
            ("0x x", 2),
        ] {
            let mut strings = StringInterner::new();
            let mut lexer = Lexer::new(source, &mut strings);
            let error = lexer.next_token().unwrap_err();
            assert_eq!(error.loc.end, error_end, "{source}");
            let token = lexer.next_token().unwrap();
            assert_eq!(lexer.text(&token), "x", "{source}");
        }
    }
}
