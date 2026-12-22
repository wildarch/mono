pub mod def;
pub mod intern;
pub mod loc;
pub mod r#type;

pub use intern::IStr;
pub use loc::{InFilePos, Loc};
pub use r#type::{StorageType, Type};

// A byte offset into the `data` of a `RegionContext`
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Value(u32);

// Index into `blocks` of `RegionContext`
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BlockRef(u32);

/// Context for a code region with expressions and/or statements.
#[derive(Debug)]
pub struct RegionContext {
    // All ops are packed and stored unaligned in `data`
    data: Vec<u8>,
    blocks: Vec<Block>,
}

#[derive(Debug)]
pub struct Block {
    ops: Vec<Value>,
}

// Unaligned reads are just as fast as aligned ones on modern x86, see:
// https://lemire.me/blog/2012/05/31/data-alignment-for-speed-myth-or-reality/

// Handle to an operation stored in packed (unaligned form).
// memory layout:
// - loc: Loc (20 bytes)
// - kind: OpKind (1 byte)
#[derive(Debug)]
pub struct Operation(*const u8);

fn load_field<T>(base: *const u8, offset: isize) -> T {
    unsafe { std::ptr::read_unaligned(base.byte_offset(offset) as *const T) }
}

impl Operation {
    pub fn loc(&self) -> Loc {
        load_field(self.0, 0)
    }

    pub fn kind(&self) -> OpKind {
        // TODO: codegen
        let k = load_field::<u8>(self.0, 20);
        match k {
            0 => OpKind::Const(ConstOp(self.0)),
            1 => OpKind::Add(AddOp(self.0)),
            _ => panic!("invalid kind {}", k),
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum OpKind {
    Const(ConstOp),
    Add(AddOp),
}

#[derive(Copy, Clone, Debug)]
pub struct ConstOp(*const u8);

#[derive(Copy, Clone, Debug)]
pub enum Const {
    Bool(bool),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    I128(i128),
    Isize(isize),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    U128(u128),
    Usize(usize),
    F32(f32),
    F64(f64),
    Bytes {
        // The bytes are stored in the next `length` bytes after the enum.
        length: u32,
    },
    /// The null pointer. The op's result type is the pointer type `*T`.
    Null,
}

impl ConstOp {
    pub fn value(&self) -> Const {
        load_field(self.0, 21)
    }
}

#[derive(Copy, Clone, Debug)]
pub struct AddOp(*const u8);

impl AddOp {
    pub fn lhs(&self) -> Value {
        load_field(self.0, 21)
    }

    pub fn rhs(&self) -> Value {
        load_field(self.0, 25)
    }
}
