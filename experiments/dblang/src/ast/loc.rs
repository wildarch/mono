use std::num::NonZeroU32;

use crate::ast::IStr;

#[derive(Clone, Copy, Debug)]
pub struct InFilePos {
    line: NonZeroU32,
    column: Option<NonZeroU32>,
}

impl InFilePos {
    pub fn start_of_file() -> InFilePos {
        InFilePos {
            line: NonZeroU32::new(1).unwrap(),
            column: NonZeroU32::new(1),
        }
    }

    pub fn line(&self) -> u32 {
        self.line.get()
    }

    pub fn column(&self) -> Option<u32> {
        self.column.map(|c| c.get())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Loc {
    pub source_file: IStr,
    pub start: InFilePos,
    /// Exclusive: the position just past the last character.
    pub end: Option<InFilePos>,
}
