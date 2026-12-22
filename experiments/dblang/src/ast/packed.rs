//! Encoding of values in the packed (unaligned) storage of a `RegionContext`.
//!
//! All reads are bounds-checked. Reading at a wrong offset can panic or return
//! a meaningless value, but is never undefined behavior.

use std::{fmt, marker::PhantomData};

use crate::ast::{Loc, Value};

/// A value that is stored in exactly `SIZE` bytes.
pub trait Packed: Copy {
    const SIZE: usize;

    /// Decodes the value at the start of `bytes`.
    fn read(bytes: &[u8]) -> Self;

    /// Appends the encoding of `self` to `out`.
    fn write(self, out: &mut Vec<u8>);
}

macro_rules! impl_packed_number {
    ($($t:ty),*) => {$(
        impl Packed for $t {
            const SIZE: usize = size_of::<$t>();

            fn read(bytes: &[u8]) -> Self {
                <$t>::from_le_bytes(*bytes.first_chunk().expect("read past the end of a region"))
            }

            fn write(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
        }
    )*};
}

impl_packed_number!(u8, u32, i32, i64, u64, f64);

impl Packed for bool {
    const SIZE: usize = 1;

    fn read(bytes: &[u8]) -> Self {
        u8::read(bytes) != 0
    }

    fn write(self, out: &mut Vec<u8>) {
        u8::from(self).write(out);
    }
}

impl Packed for Loc {
    const SIZE: usize = 2 * u32::SIZE;

    fn read(bytes: &[u8]) -> Self {
        Loc {
            start: u32::read(bytes),
            end: u32::read(&bytes[u32::SIZE..]),
        }
    }

    fn write(self, out: &mut Vec<u8>) {
        self.start.write(out);
        self.end.write(out);
    }
}

impl Packed for Value {
    const SIZE: usize = u32::SIZE;

    fn read(bytes: &[u8]) -> Self {
        Value(u32::read(bytes))
    }

    fn write(self, out: &mut Vec<u8>) {
        self.0.write(out);
    }
}

/// `None` is stored as `Value::NONE`, which is never the offset of an op.
impl Packed for Option<Value> {
    const SIZE: usize = Value::SIZE;

    fn read(bytes: &[u8]) -> Self {
        Some(Value::read(bytes)).filter(|&v| v != Value::NONE)
    }

    fn write(self, out: &mut Vec<u8>) {
        self.unwrap_or(Value::NONE).write(out);
    }
}

/// A list of packed values: a `u32` length, followed by the items.
#[derive(Clone, Copy)]
pub struct List<'a, T> {
    /// Only the items, without the length.
    bytes: &'a [u8],
    item: PhantomData<T>,
}

impl<'a, T: Packed> List<'a, T> {
    /// Decodes the list at the start of `bytes`.
    pub(super) fn read(bytes: &'a [u8]) -> Self {
        let len = u32::read(bytes) as usize;
        List {
            bytes: &bytes[u32::SIZE..][..len * T::SIZE],
            item: PhantomData,
        }
    }

    pub(super) fn write(items: &[T], out: &mut Vec<u8>) {
        u32::try_from(items.len())
            .expect("list is too long")
            .write(out);
        for item in items {
            item.write(out);
        }
    }

    /// The number of bytes that the list takes up, including its length.
    pub(super) fn packed_size(&self) -> usize {
        u32::SIZE + self.bytes.len()
    }

    pub fn len(&self) -> usize {
        self.bytes.len() / T::SIZE
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn get(&self, index: usize) -> Option<T> {
        self.iter().nth(index)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = T> + DoubleEndedIterator + use<'a, T> {
        self.bytes.chunks_exact(T::SIZE).map(T::read)
    }
}

impl<'a> List<'a, u8> {
    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }
}

impl<T: Packed + fmt::Debug> fmt::Debug for List<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}
