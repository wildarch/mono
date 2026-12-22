//! Computes the values of character and string literals.

use crate::{
    ir::{InFilePos, Loc},
    parse::{
        ParseError, ParseResult,
        lexer::{Token, TokenKind},
    },
};

/// The value of a character literal.
pub fn decode_char(token: &Token) -> ParseResult<u8> {
    assert_eq!(token.kind, TokenKind::Char);
    let bytes = decode(token)?;
    assert_eq!(bytes.len(), 1, "the lexer only accepts one ASCII character");
    Ok(bytes[0])
}

/// The bytes of a string literal, including the zero byte that is appended to its contents.
pub fn decode_string(token: &Token) -> ParseResult<Vec<u8>> {
    assert_eq!(token.kind, TokenKind::String);
    let mut bytes = decode(token)?;
    bytes.push(0);
    Ok(bytes)
}

/// Replaces the escape sequences in the body of `token`, of which the lexer has checked the syntax.
fn decode(token: &Token) -> ParseResult<Vec<u8>> {
    let body = token.body;
    let mut bytes = Vec::with_capacity(body.len());
    let mut pos = 0;
    while let Some(len) = body[pos..].find('\\') {
        let start = pos + len;
        bytes.extend_from_slice(&body.as_bytes()[pos..start]);
        // The character after the backslash is always ASCII.
        pos = start + 2;
        bytes.push(match body.as_bytes()[start + 1] {
            c @ (b'\'' | b'"' | b'?' | b'\\') => c,
            b'a' => 0x07,
            b'b' => 0x08,
            b'f' => 0x0C,
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'v' => 0x0B,
            b'x' => {
                // Any number of digits is allowed, as long as the value fits.
                let digits = &body[pos..];
                let len = digits
                    .find(|c: char| !c.is_ascii_hexdigit())
                    .unwrap_or(digits.len());
                pos += len;
                u8::from_str_radix(&digits[..len], 16).map_err(|_| ParseError {
                    loc: loc_in_body(token, start, pos),
                    message: format!(
                        "value of escape sequence '{}' does not fit in a u8",
                        &body[start..pos]
                    ),
                })?
            }
            c => unreachable!("the lexer rejects the escape sequence '\\{}'", c as char),
        });
    }
    bytes.extend_from_slice(&body.as_bytes()[pos..]);
    Ok(bytes)
}

/// The location of the bytes `start..end` of the body of a literal.
fn loc_in_body(token: &Token, start: usize, end: usize) -> Loc {
    // A literal is on a single line, and its body starts after the quote.
    let position = |offset: usize| InFilePos {
        line: token.loc.start.line,
        column: token.loc.start.column + 1 + token.body[..offset].chars().count(),
    };
    Loc {
        source_file: token.loc.source_file,
        start: position(start),
        end: position(end),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir::Program, parse::lexer::lex};

    /// Decodes the only token in `source`. Errors are formatted as `start-end: message`, in columns.
    fn decode_with<T>(source: &str, f: fn(&Token) -> ParseResult<T>) -> Result<T, String> {
        let file = Program::new().add_source_file("test.dblang");
        let mut tokens = Vec::new();
        lex(source, file, InFilePos::start_of_file(), &mut tokens).unwrap();
        assert_eq!(tokens.len(), 1);
        f(&tokens[0]).map_err(|e| {
            assert_eq!((e.loc.start.line, e.loc.end.line), (1, 1));
            format!("{}-{}: {e}", e.loc.start.column, e.loc.end.column)
        })
    }

    fn char(source: &str) -> Result<u8, String> {
        decode_with(source, decode_char)
    }

    fn string(source: &str) -> Result<Vec<u8>, String> {
        decode_with(source, decode_string)
    }

    #[test]
    fn chars() {
        for (source, value) in [
            ("'x'", b'x'),
            ("'\"'", b'"'),
            (r"'\''", 0x27),
            (r#"'\"'"#, 0x22),
            (r"'\?'", 0x3F),
            (r"'\\'", 0x5C),
            (r"'\a'", 0x07),
            (r"'\b'", 0x08),
            (r"'\f'", 0x0C),
            (r"'\n'", 0x0A),
            (r"'\r'", 0x0D),
            (r"'\t'", 0x09),
            (r"'\v'", 0x0B),
            (r"'\x0'", 0x00),
            (r"'\x41'", 0x41),
            (r"'\xfF'", 0xFF),
            (r"'\x000041'", 0x41),
        ] {
            assert_eq!(char(source), Ok(value), "{source}");
        }
    }

    #[test]
    fn strings() {
        for (source, value) in [
            (r#""""#, &b"\0"[..]),
            (r#""it's""#, b"it's\0"),
            (r#""a\"b""#, b"a\"b\0"),
            // An escaped backslash does not start another escape sequence.
            (r#""\\n\\""#, b"\\n\\\0"),
            (r#""\n\t\x7F\x00.""#, b"\n\t\x7F\0.\0"),
            // Other characters are encoded as UTF-8, but an escape is a single byte.
            (r#""é\xe9""#, b"\xC3\xA9\xE9\0"),
            // A hexadecimal escape ends at the first character that is not a hex digit.
            (r#""\x41g\x42é""#, b"AgB\xC3\xA9\0"),
        ] {
            assert_eq!(string(source).as_deref(), Ok(value), "{source}");
        }
    }

    #[test]
    fn hex_escape_out_of_range() {
        assert_eq!(
            char(r"'\x141'").unwrap_err(),
            r"2-7: value of escape sequence '\x141' does not fit in a u8"
        );
        // Columns count characters, not bytes.
        assert_eq!(
            string(r#""é\n\x100 ""#).unwrap_err(),
            r"5-10: value of escape sequence '\x100' does not fit in a u8"
        );
        assert!(string(r#""\xFFFFFFFFFFFFFFFFFFFFFFFF""#).is_err());
    }
}
