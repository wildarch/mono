/// A range of bytes in a source file. The file itself is stored once per `Def`.
// TODO: map offsets to line and column for error messages, e.g. with a table of
// the offsets at which lines start. The lexer has to produce byte offsets first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loc {
    pub start: u32,
    /// Exclusive: the offset just past the last character.
    pub end: u32,
}
