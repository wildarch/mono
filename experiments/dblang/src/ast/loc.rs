/// A range of bytes in a source file. The file itself is stored once per `Def`.
///
/// Correct programs never need the line and column, so these are not stored.
// TODO: compute the line and column by scanning the source file, only when reporting
// an error. The lexer has to produce byte offsets first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loc {
    pub start: u32,
    /// Exclusive: the offset just past the last character.
    pub end: u32,
}
