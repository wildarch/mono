use std::collections::HashMap;

use crate::ast::{IStr, packed::Packed};

// TODO: store a loc, so that an error such as an unknown type can point at the type.
// It must not take part in interning: the same function type can occur in many places.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Type {
    pub basic_type: BasicType,
    pub pointer_depth: u32,
}

#[derive(Debug)]
pub enum StorageType {
    Value(Type),
    /// `length` consecutive elements of type `elem_type`.
    Array {
        elem_type: Type,
        // TODO: the grammar allows any expression, so this should be a `Value`.
        // The definition then needs a region, see `Def`.
        length: usize,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BasicType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    I128,
    Isize,
    U8,
    U16,
    U32,
    U64,
    U128,
    Usize,
    F32,
    F64,
    /// Only valid behind a pointer. A function that returns nothing has no return type instead.
    Void,
    // TODO: support paths, e.g. `c::Point` for a type from an imported file.
    Named(IStr),
    Function(FunctionTypeRef),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FunctionTypeInfo {
    pub inputs: Box<[Type]>,
    /// `None` if the function returns nothing, also if this is written as `-> void`.
    pub output: Option<Type>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FunctionTypeRef(u32);

/// Stored as a tag, followed by the index of a `Named` or `Function` type, or 0.
impl Packed for BasicType {
    const SIZE: usize = u8::SIZE + u32::SIZE;

    fn read(bytes: &[u8]) -> Self {
        let index = u32::read(&bytes[u8::SIZE..]);
        match u8::read(bytes) {
            0 => BasicType::Bool,
            1 => BasicType::I8,
            2 => BasicType::I16,
            3 => BasicType::I32,
            4 => BasicType::I64,
            5 => BasicType::I128,
            6 => BasicType::Isize,
            7 => BasicType::U8,
            8 => BasicType::U16,
            9 => BasicType::U32,
            10 => BasicType::U64,
            11 => BasicType::U128,
            12 => BasicType::Usize,
            13 => BasicType::F32,
            14 => BasicType::F64,
            15 => BasicType::Void,
            16 => BasicType::Named(IStr::read(&bytes[u8::SIZE..])),
            17 => BasicType::Function(FunctionTypeRef(index)),
            t => panic!("invalid type tag {t}"),
        }
    }

    fn write(self, out: &mut Vec<u8>) {
        let (tag, index): (u8, u32) = match self {
            BasicType::Bool => (0, 0),
            BasicType::I8 => (1, 0),
            BasicType::I16 => (2, 0),
            BasicType::I32 => (3, 0),
            BasicType::I64 => (4, 0),
            BasicType::I128 => (5, 0),
            BasicType::Isize => (6, 0),
            BasicType::U8 => (7, 0),
            BasicType::U16 => (8, 0),
            BasicType::U32 => (9, 0),
            BasicType::U64 => (10, 0),
            BasicType::U128 => (11, 0),
            BasicType::Usize => (12, 0),
            BasicType::F32 => (13, 0),
            BasicType::F64 => (14, 0),
            BasicType::Void => (15, 0),
            BasicType::Named(name) => {
                16u8.write(out);
                name.write(out);
                return;
            }
            BasicType::Function(f) => (17, f.0),
        };
        tag.write(out);
        index.write(out);
    }
}

impl Packed for Type {
    const SIZE: usize = BasicType::SIZE + u32::SIZE;

    fn read(bytes: &[u8]) -> Self {
        Type {
            basic_type: BasicType::read(bytes),
            pointer_depth: u32::read(&bytes[BasicType::SIZE..]),
        }
    }

    fn write(self, out: &mut Vec<u8>) {
        self.basic_type.write(out);
        self.pointer_depth.write(out);
    }
}

/// The tag of a type that is `None`.
const NO_TYPE: u8 = u8::MAX;

impl Packed for Option<Type> {
    const SIZE: usize = Type::SIZE;

    fn read(bytes: &[u8]) -> Self {
        (u8::read(bytes) != NO_TYPE).then(|| Type::read(bytes))
    }

    fn write(self, out: &mut Vec<u8>) {
        match self {
            Some(t) => t.write(out),
            None => out.extend_from_slice(&[NO_TYPE; Self::SIZE]),
        }
    }
}

// TODO: generalize to multiple info types with unaligned storage
pub struct ComplexTypeStorage {
    // TODO: optimize storage
    data: Vec<FunctionTypeInfo>,
    map: HashMap<FunctionTypeInfo, FunctionTypeRef>,
}

impl ComplexTypeStorage {
    pub fn new() -> Self {
        ComplexTypeStorage {
            data: Vec::new(),
            map: HashMap::new(),
        }
    }

    pub fn get_or_intern_func(&mut self, f: &FunctionTypeInfo) -> FunctionTypeRef {
        if let Some(fref) = self.map.get(f) {
            return *fref;
        }

        let fref = FunctionTypeRef(u32::try_from(self.data.len()).expect("too many types"));
        self.data.push(f.clone());
        self.map.insert(f.clone(), fref);
        fref
    }

    pub fn func(&self, f: FunctionTypeRef) -> &FunctionTypeInfo {
        &self.data[f.0 as usize]
    }
}
