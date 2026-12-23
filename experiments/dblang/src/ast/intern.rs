use std::hash::{BuildHasher, RandomState};

use crate::ast::packed::Packed;

/// An interned string.
///
/// Equal `IStr`s refer to equal strings. The converse only holds for strings of at most
/// `MAX_DEDUP_LEN` bytes, because longer strings are not deduplicated.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct IStr(u32);

/// Interned bytes, which can be invalid UTF-8. Equality works as for `IStr`.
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

/// Strings longer than this many bytes are not deduplicated: every call to intern one adds a new
/// entry. Long strings are rare, and duplicate long strings are even rarer, so little space is
/// wasted. Having long strings in the hash table would make growing it expensive, because that
/// rehashes every key.
///
/// The lexer rejects identifiers longer than this, so identifiers can be compared by their `IStr`.
///
/// This is also the longest length that is stored in a single byte, see `StringInterner::data`.
pub const MAX_DEDUP_LEN: usize = 254;

/// First byte of an entry longer than `MAX_DEDUP_LEN`.
const LONG: u8 = u8::MAX;
const _: () = assert!(MAX_DEDUP_LEN < LONG as usize);

/// Interns strings and byte sequences, which share their storage.
/// Those longer than `MAX_DEDUP_LEN` are stored, but not deduplicated.
pub struct StringInterner {
    /// Every entry is a length, followed by that many bytes. The length is a single byte if it is
    /// at most `MAX_DEDUP_LEN`. Otherwise it is the byte `LONG`, followed by a native-endian `u32`.
    /// `IStr` and `IBytes` hold the offset of an entry.
    data: Vec<u8>,
    /// Hash table with linear probing, containing the offsets of all entries of at most
    /// `MAX_DEDUP_LEN` bytes.
    /// The length is zero or a power of two, and at least one slot is `EMPTY` if non-zero.
    slots: Vec<u32>,
    /// Number of entries in `slots`.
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
        if bytes.len() > MAX_DEDUP_LEN {
            let len = u32::try_from(bytes.len()).expect("string too long");
            let [a, b, c, d] = len.to_ne_bytes();
            return self.push_entry(&[LONG, a, b, c, d], bytes);
        }

        // Keep at least a quarter of the slots empty, so that probe sequences stay short.
        if self.len >= self.slots.len() / 4 * 3 {
            self.grow();
        }

        let slot = self.find_slot(bytes);
        if self.slots[slot] != EMPTY {
            return self.slots[slot];
        }

        let offset = self.push_entry(&[bytes.len() as u8], bytes);
        self.slots[slot] = offset;
        self.len += 1;
        offset
    }

    /// Appends an entry to `data` and returns its offset, without adding it to `slots`.
    /// `len` is the encoded length of `bytes`.
    fn push_entry(&mut self, len: &[u8], bytes: &[u8]) -> u32 {
        let offset = u32::try_from(self.data.len())
            .ok()
            .filter(|&o| o != EMPTY)
            .expect("too much string data");
        self.data.extend_from_slice(len);
        self.data.extend_from_slice(bytes);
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
        let (&len, rest) = self.data[offset as usize..]
            .split_first()
            .expect("offset refers to an entry");
        if len != LONG {
            return &rest[..len as usize];
        }
        let (len, rest) = rest
            .split_first_chunk()
            .expect("a long entry has a u32 length");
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

    /// Lengths around the points where the encoding of the length changes.
    #[test]
    fn entry_sizes() {
        for (len, header) in [
            (0, 1),
            (1, 1),
            (254, 1),
            (255, 5),
            (256, 5),
            (257, 5),
            (70_000, 5),
        ] {
            let mut strings = StringInterner::new();
            let input = "x".repeat(len);
            let id = strings.get_or_intern(&input);
            assert_eq!(strings.data.len(), header + len);
            // Must not be affected by the entry after it.
            let next = strings.get_or_intern("next");
            assert_eq!(strings.get(id), input);
            assert_eq!(strings.get(next), "next");
        }
    }

    #[test]
    fn long_strings_are_not_deduplicated() {
        let mut strings = StringInterner::new();
        let short = "x".repeat(MAX_DEDUP_LEN);
        let long = "x".repeat(MAX_DEDUP_LEN + 1);
        assert_eq!(strings.get_or_intern(&short), strings.get_or_intern(&short));
        let (a, b) = (strings.get_or_intern(&long), strings.get_or_intern(&long));
        assert_ne!(a, b);
        assert_eq!(strings.get(a), long);
        assert_eq!(strings.get(b), long);
        assert_eq!(strings.len, 1);
    }
}
