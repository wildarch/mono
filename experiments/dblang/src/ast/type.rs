use std::collections::HashMap;

use crate::ast::IStr;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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
        length: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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
    Named(IStr),
    Function(FunctionTypeRef),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FunctionTypeInfo {
    pub inputs: Box<[Type]>,
    pub output: Option<Type>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct FunctionTypeRef(u32);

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
