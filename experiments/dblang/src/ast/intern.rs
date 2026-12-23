use std::hash::{BuildHasher, RandomState};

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

/// Marks an unused slot in `StringInterner::slots`. Never the offset of an entry.
const EMPTY: u32 = u32::MAX;

/// Interns strings and byte sequences, which share their storage.
pub struct StringInterner {
    /// Every entry is a native-endian `u32` length, followed by that many bytes.
    /// `IStr` and `IBytes` hold the offset of an entry.
    data: Vec<u8>,
    /// Hash table with linear probing, containing the offsets of all entries.
    /// The length is zero or a power of two, and at least one slot is `EMPTY` if non-zero.
    slots: Vec<u32>,
    /// Number of entries.
    len: usize,
    hasher: RandomState,
}

impl StringInterner {
    pub fn new() -> Self {
        StringInterner {
            data: Vec::new(),
            slots: Vec::new(),
            len: 0,
            hasher: RandomState::new(),
        }
    }

    pub fn get_or_intern(&mut self, s: &str) -> IStr {
        IStr(self.intern(s.as_bytes()))
    }

    pub fn get_or_intern_bytes(&mut self, bytes: &[u8]) -> IBytes {
        IBytes(self.intern(bytes))
    }

    fn intern(&mut self, bytes: &[u8]) -> u32 {
        // Keep at least a quarter of the slots empty, so that probe sequences stay short.
        if self.len >= self.slots.len() / 4 * 3 {
            self.grow();
        }

        let slot = self.find_slot(bytes);
        if self.slots[slot] != EMPTY {
            return self.slots[slot];
        }

        let offset = u32::try_from(self.data.len())
            .ok()
            .filter(|&o| o != EMPTY)
            .expect("too much string data");
        let len = u32::try_from(bytes.len()).expect("string too long");
        self.data.extend_from_slice(&len.to_ne_bytes());
        self.data.extend_from_slice(bytes);
        self.slots[slot] = offset;
        self.len += 1;
        offset
    }

    /// Returns the slot containing `bytes`, or the empty slot where it should be inserted.
    fn find_slot(&self, bytes: &[u8]) -> usize {
        let mask = self.slots.len() - 1;
        let mut slot = self.hasher.hash_one(bytes) as usize & mask;
        while self.slots[slot] != EMPTY && self.entry(self.slots[slot]) != bytes {
            slot = (slot + 1) & mask;
        }
        slot
    }

    fn grow(&mut self) {
        let capacity = (self.slots.len() * 2).max(16);
        let old = std::mem::replace(&mut self.slots, vec![EMPTY; capacity]);
        for offset in old.into_iter().filter(|&o| o != EMPTY) {
            let slot = self.find_slot(self.entry(offset));
            self.slots[slot] = offset;
        }
    }

    fn entry(&self, offset: u32) -> &[u8] {
        let (len, rest) = self.data[offset as usize..]
            .split_first_chunk()
            .expect("offset refers to an entry");
        &rest[..u32::from_ne_bytes(*len) as usize]
    }

    pub fn get(&self, s: IStr) -> &str {
        str::from_utf8(self.entry(s.0)).expect("an IStr is only created from a str")
    }

    pub fn get_bytes(&self, b: IBytes) -> &[u8] {
        self.entry(b.0)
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

    #[test]
    fn many_strings() {
        let mut strings = StringInterner::new();
        // Starts with the empty string.
        let inputs: Vec<String> = (0..1000)
            .map(|i| "x".repeat(i % 7) + &i.to_string()[1..])
            .collect();
        let ids: Vec<IStr> = inputs.iter().map(|s| strings.get_or_intern(s)).collect();
        let data_len = strings.data.len();
        for (input, &id) in inputs.iter().zip(&ids) {
            assert_eq!(strings.get(id), input);
            assert_eq!(strings.get_or_intern(input), id);
        }
        assert_eq!(strings.data.len(), data_len);
    }
}
