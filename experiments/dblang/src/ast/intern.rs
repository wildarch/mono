use std::collections::HashMap;

use crate::ast::packed::Packed;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IStr(u32);

/// Interned bytes, which can be invalid UTF-8.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IBytes(u32);

impl Packed for IStr {
    const SIZE: usize = u32::SIZE;

    fn read(bytes: &[u8]) -> Self {
        IStr(u32::read(bytes))
    }

    fn write(self, out: &mut Vec<u8>) {
        self.0.write(out);
    }
}

impl Packed for IBytes {
    const SIZE: usize = u32::SIZE;

    fn read(bytes: &[u8]) -> Self {
        IBytes(u32::read(bytes))
    }

    fn write(self, out: &mut Vec<u8>) {
        self.0.write(out);
    }
}

/// `None` is stored as `u32::MAX`, which is never the index of a string.
impl Packed for Option<IStr> {
    const SIZE: usize = IStr::SIZE;

    fn read(bytes: &[u8]) -> Self {
        Some(IStr::read(bytes)).filter(|s| s.0 != u32::MAX)
    }

    fn write(self, out: &mut Vec<u8>) {
        self.map_or(u32::MAX, |s| s.0).write(out);
    }
}

/// Interns strings and byte sequences, which share their storage.
pub struct StringInterner {
    // TODO: optimize storage
    data: Vec<Box<[u8]>>,
    map: HashMap<Box<[u8]>, u32>,
}

impl StringInterner {
    pub fn new() -> Self {
        StringInterner {
            data: Vec::new(),
            map: HashMap::new(),
        }
    }

    pub fn get_or_intern(&mut self, s: &str) -> IStr {
        IStr(self.intern(s.as_bytes()))
    }

    pub fn get_or_intern_bytes(&mut self, bytes: &[u8]) -> IBytes {
        IBytes(self.intern(bytes))
    }

    fn intern(&mut self, bytes: &[u8]) -> u32 {
        if let Some(index) = self.map.get(bytes) {
            return *index;
        }

        let index = u32::try_from(self.data.len())
            .ok()
            .filter(|&i| i != u32::MAX)
            .expect("too many strings");
        self.data.push(bytes.into());
        self.map.insert(bytes.into(), index);
        index
    }

    pub fn get(&self, s: IStr) -> &str {
        str::from_utf8(&self.data[s.0 as usize]).expect("an IStr is only created from a str")
    }

    pub fn get_bytes(&self, b: IBytes) -> &[u8] {
        &self.data[b.0 as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_and_bytes() {
        let mut strings = StringInterner::new();
        let a = strings.get_or_intern("é");
        let same = strings.get_or_intern_bytes("é".as_bytes());
        let invalid = strings.get_or_intern_bytes(b"\xE9\0");
        assert_eq!(strings.get_or_intern("é"), a);
        assert_eq!(strings.get_or_intern_bytes(b"\xE9\0"), invalid);
        assert_ne!(same, invalid);
        assert_eq!(strings.get(a), "é");
        assert_eq!(strings.get_bytes(same), "é".as_bytes());
        assert_eq!(strings.get_bytes(invalid), b"\xE9\0");
    }
}
