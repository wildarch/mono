//! Splits source text into tokens, one at a time.

use std::fmt;

use crate::ast::{
    IBytes, IStr, Loc,
    intern::{MAX_DEDUP_LEN, StringInterner},
};

macro_rules! token_kinds {
    (
        payload { $($(#[$pattr:meta])* $pkind:ident($ptype:ty) => $pname:literal,)* }
        other { $($(#[$attr:meta])* $kind:ident => $name:literal,)* }
        keywords { $($kw:ident => $kw_name:literal, $kw_str:literal,)* }
    ) => {
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub enum TokenKind {
            $($(#[$pattr])* $pkind($ptype),)*
            $($(#[$attr])* $kind,)*
            $($kw,)*
        }

        impl TokenKind {
            /// Name of the token kind, as used in debug and test output.
            pub fn name(self) -> &'static str {
                match self {
                    $(TokenKind::$pkind(_) => $pname,)*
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
    payload {
        Ident(IStr) => "IDENT",
        /// Never negative: a minus sign is a separate token.
        Int(u64) => "INT",
        Float(f64) => "FLOAT",
        /// The decoded bytes, including the zero byte at the end. These can be invalid UTF-8.
        String(IBytes) => "STRING",
        Char(u8) => "CHAR",
    }
    other {
        /// The end of the input.
        Eof => "EOF",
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

/// Produces the tokens of a source file. Identifiers and string literals are interned in `strings`.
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

    /// The source text of `token`, as written: literals are not decoded.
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
            return self.lex_ident();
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

    fn lex_ident(&mut self) -> LexResult<Token> {
        let start = self.offset;
        while self.cur().is_some_and(is_identifier_continue) {
            self.eat();
        }

        let text = &self.source[start..self.offset];
        // Longer identifiers would not be deduplicated, so equal ones would have different `IStr`s.
        if text.len() > MAX_DEDUP_LEN {
            return self.error(
                start,
                format!("identifier is longer than {MAX_DEDUP_LEN} characters"),
            );
        }
        let kind = TokenKind::keyword(text)
            .unwrap_or_else(|| TokenKind::Ident(self.strings.get_or_intern(text)));
        Ok(self.token(start, kind))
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

        let mut radix = 10;
        let mut is_float = false;
        if self.starts_with("0x") || self.starts_with("0X") {
            // hex notation, e.g. 0xDEADBEEF
            radix = 16;
            self.eat();
            self.eat();
            if !self.eat_digit_seq(is_hex) {
                return self.error(start, "expected hex digit after '0x'");
            }
        } else if self.starts_with("0b") || self.starts_with("0B") {
            // binary notation, e.g. 0b1010
            radix = 2;
            self.eat();
            self.eat();
            if !self.eat_digit_seq(is_binary) {
                return self.error(start, "expected binary digit after '0b'");
            }
        } else {
            let has_int_part = self.eat_digit_seq(is_digit);
            if self.try_eat(b'.') {
                // float notation, e.g. 3.14, 1. or .5
                is_float = true;
                let has_frac_part = self.eat_digit_seq(is_digit);
                debug_assert!(has_int_part || has_frac_part);
            }

            if matches!(self.cur(), Some(b'e' | b'E')) {
                // exponent, e.g. 1e9
                is_float = true;
                self.eat();
                if matches!(self.cur(), Some(b'+' | b'-')) {
                    self.eat();
                }

                if !self.eat_digit_seq(is_digit) {
                    return self.error(start, "expected digit in exponent");
                }
            }

            if !is_float && self.source.as_bytes()[start] == b'0' && self.offset - start > 1 {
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

        let digits = self.source[start..self.offset].replace('_', "");
        let kind = if is_float {
            TokenKind::Float(digits.parse().expect("the syntax was checked above"))
        } else {
            // Skip the 0x or 0b.
            let digits = if radix == 10 { &digits } else { &digits[2..] };
            // The syntax was checked above, so this can only overflow.
            let Ok(value) = u64::from_str_radix(digits, radix) else {
                return self.error(start, "value of integer literal does not fit in a u64");
            };
            TokenKind::Int(value)
        };
        Ok(self.token(start, kind))
    }

    /// Returns the value of the escape sequence, or `None` if the literal ends after the
    /// backslash. The caller must report that as an unterminated literal.
    fn eat_escape_seq(&mut self) -> LexResult<Option<u8>> {
        debug_assert_eq!(self.cur(), Some(b'\\'));
        let start = self.offset;
        self.eat();
        let Some(c) = self.cur().filter(|&c| c != b'\n') else {
            return Ok(None);
        };
        self.eat();

        let value = match c {
            b'\'' | b'"' | b'?' | b'\\' => c,
            b'a' => 0x07,
            b'b' => 0x08,
            b'f' => 0x0C,
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'v' => 0x0B,
            b'x' => {
                let digits_start = self.offset;
                while self.cur().is_some_and(is_hex) {
                    self.eat();
                }

                let digits = &self.source[digits_start..self.offset];
                if digits.is_empty() {
                    return self.error(start, "expected hex digit in escape sequence");
                }
                // Any number of digits is allowed, as long as the value fits.
                let Ok(value) = u8::from_str_radix(digits, 16) else {
                    return self.error(
                        start,
                        format!(
                            "value of escape sequence '{}' does not fit in a u8",
                            &self.source[start..self.offset]
                        ),
                    );
                };
                value
            }
            _ => {
                return self.error(
                    start,
                    format!("invalid escape sequence: {}", describe_char(c)),
                );
            }
        };
        Ok(Some(value))
    }

    fn lex_char(&mut self) -> LexResult<Token> {
        debug_assert_eq!(self.cur(), Some(b'\''));
        let start = self.offset;
        self.eat();

        let value = match self.cur() {
            None | Some(b'\n') => {
                return self.error(start, "unterminated character literal");
            }
            Some(b'\'') => {
                self.eat();
                return self.error(start, "empty character literal");
            }
            Some(b'\\') => match self.eat_escape_seq()? {
                Some(value) => value,
                None => return self.error(start, "unterminated character literal"),
            },
            Some(c) if !c.is_ascii() => {
                self.eat();
                return self.error(start, "non-ASCII character in character literal");
            }
            Some(c) => {
                self.eat();
                c
            }
        };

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

        Ok(self.token(start, TokenKind::Char(value)))
    }

    fn lex_string(&mut self) -> LexResult<Token> {
        debug_assert_eq!(self.cur(), Some(b'"'));
        let start = self.offset;
        self.eat();
        let mut bytes = Vec::new();
        loop {
            match self.cur() {
                None | Some(b'\n') => {
                    return self.error(start, "unterminated string literal");
                }
                Some(b'"') => {
                    self.eat();
                    bytes.push(0);
                    let bytes = self.strings.get_or_intern_bytes(&bytes);
                    return Ok(self.token(start, TokenKind::String(bytes)));
                }
                Some(b'\\') => match self.eat_escape_seq()? {
                    Some(value) => bytes.push(value),
                    None => return self.error(start, "unterminated string literal"),
                },
                Some(_) => {
                    let char_start = self.offset;
                    self.eat();
                    bytes.extend_from_slice(&self.source.as_bytes()[char_start..self.offset]);
                }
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
        let path = "lexer.test";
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
            if matches!(token.kind, TokenKind::String(_) | TokenKind::Char(_)) {
                text = &text[1..text.len() - 1];
            }
            out += &format!("{}: {} '{text}'\n", fmt_loc(source, token.loc), token.kind);
        }
        if let Some(e) = error {
            out += &format!("{}: error: {e}\n", fmt_loc(source, e.loc));
        }
        out
    }

    /// Runs the golden tests in `lexer.test`.
    #[test]
    fn golden() {
        let input_end = format!("\n{}\n", "-".repeat(80));
        let case_end = format!("{}\n", "=".repeat(80));
        let mut count = 0;
        for case in include_str!("lexer.test").split_terminator(&case_end) {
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
        let string = lexer.strings().get_or_intern_bytes(b"x\0");
        let kinds: Vec<_> = tokens.into_iter().map(|t| t.kind).collect();
        assert_eq!(
            kinds,
            [
                TokenKind::Ident(x),
                TokenKind::Let,
                TokenKind::Ident(y),
                TokenKind::String(string),
                TokenKind::Ident(x),
            ]
        );
        assert_eq!(strings.get(y), "y");
    }

    #[test]
    fn identifier_length_limit() {
        let mut strings = StringInterner::new();
        let longest = "x".repeat(254);
        let ident = literal_in(&longest, &mut strings).unwrap();
        assert_eq!(literal_in(&longest, &mut strings), Ok(ident));
        assert_eq!(
            literal_in(&"x".repeat(255), &mut strings).unwrap_err(),
            "0-255: identifier is longer than 254 characters"
        );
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

    /// Lexes the only token in `source`. Errors are formatted as `start-end: message`.
    fn literal(source: &str) -> Result<TokenKind, String> {
        literal_in(source, &mut StringInterner::new())
    }

    fn literal_in(source: &str, strings: &mut StringInterner) -> Result<TokenKind, String> {
        let mut lexer = Lexer::new(source, strings);
        let token = lexer
            .next_token()
            .map_err(|e| format!("{}-{}: {e}", e.loc.start, e.loc.end))?;
        assert_eq!(lexer.next_token().unwrap().kind, TokenKind::Eof);
        Ok(token.kind)
    }

    #[test]
    fn numbers() {
        for (source, value) in [
            ("0", 0),
            ("1_000", 1000),
            ("0xfF_00", 0xFF00),
            ("0XA", 10),
            ("0b1_01", 5),
            ("0x00000000000000000001", 1),
            ("18446744073709551615", u64::MAX),
            ("0xFFFF_FFFF_FFFF_FFFF", u64::MAX),
        ] {
            assert_eq!(literal(source), Ok(TokenKind::Int(value)), "{source}");
        }
        for (source, value) in [
            ("1.", 1.0),
            (".5", 0.5),
            ("1_0.2_5", 10.25),
            ("0e0", 0.0),
            ("1e3", 1000.0),
            ("2.5E-1", 0.25),
            ("1.e+2", 100.0),
        ] {
            assert_eq!(literal(source), Ok(TokenKind::Float(value)), "{source}");
        }
        for source in ["18446744073709551616", "0x1_0000_0000_0000_0000"] {
            assert_eq!(
                literal(source),
                Err(format!(
                    "0-{}: value of integer literal does not fit in a u64",
                    source.len()
                ))
            );
        }
    }

    #[test]
    fn chars() {
        for (source, value) in [
            ("'x'", b'x'),
            ("'\"'", b'"'),
            (r"'\''", b'\''),
            (r#"'\"'"#, b'"'),
            (r"'\?'", b'?'),
            (r"'\\'", b'\\'),
            (r"'\a'", 0x07),
            (r"'\b'", 0x08),
            (r"'\f'", 0x0C),
            (r"'\n'", 0x0A),
            (r"'\r'", 0x0D),
            (r"'\t'", 0x09),
            (r"'\v'", 0x0B),
            (r"'\x0'", 0x00),
            (r"'\xfF'", 0xFF),
            (r"'\x000041'", 0x41),
        ] {
            assert_eq!(literal(source), Ok(TokenKind::Char(value)), "{source}");
        }
    }

    #[test]
    fn strings() {
        for (source, value) in [
            (r#""""#, &b"\0"[..]),
            (r#""a\"b""#, b"a\"b\0"),
            (r#""\\n\\""#, b"\\n\\\0"),
            // Other characters are encoded as UTF-8, but an escape is a single byte.
            (r#""é\xe9""#, b"\xC3\xA9\xE9\0"),
            // A hexadecimal escape ends at the first character that is not a hex digit.
            (r#""\x41g\x42é""#, b"AgB\xC3\xA9\0"),
        ] {
            let mut strings = StringInterner::new();
            let Ok(TokenKind::String(bytes)) = literal_in(source, &mut strings) else {
                panic!("expected a string: {source}");
            };
            assert_eq!(strings.get_bytes(bytes), value, "{source}");
        }
    }

    #[test]
    fn hex_escape_out_of_range() {
        assert_eq!(
            literal(r"'\x141'").unwrap_err(),
            r"1-6: value of escape sequence '\x141' does not fit in a u8"
        );
        assert_eq!(
            literal(r#""é\x100""#).unwrap_err(),
            r"3-8: value of escape sequence '\x100' does not fit in a u8"
        );
    }
}
