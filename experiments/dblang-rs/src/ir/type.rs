use std::{fmt, sync::Arc};

use crate::ir::{
    BasicType::{Array, Enum, Struct},
    DefRef,
};

#[derive(Clone, Debug)]
pub enum BasicType {
    Unresolved,
    Void,
    Bool,
    Char,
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
    // Compound/nested types
    Struct(DefRef),                       // TODO: type info
    Enum(DefRef),                         // TODO: type info
    Array(Arc<Box<ArrayTypeInfo>>),       // Fixed-size array, TODO: type info
    Function(Arc<Box<FunctionTypeInfo>>), // Function reference, TODO: type info
}

#[derive(Clone, Debug)]
pub struct Type {
    pub basic_type: BasicType,
    pub pointer_depth: u32,
}

#[derive(Clone, Debug)]
pub struct ArrayTypeInfo {
    pub length: usize,
    pub elem_type: Type,
}

#[derive(Clone, Debug)]
pub struct FunctionTypeInfo {
    pub inputs: Vec<Type>,
    pub output: Type,
}

impl Type {
    pub fn basic(basic_type: BasicType) -> Type {
        Type {
            basic_type,
            pointer_depth: 0,
        }
    }

    pub fn for_struct(def: DefRef) -> Type {
        Type::basic(Struct(def))
    }

    pub fn for_enum(def: DefRef) -> Type {
        Type::basic(Enum(def))
    }

    pub fn for_array(length: usize, elem_type: Type) -> Type {
        Type::basic(Array(Arc::new(Box::new(ArrayTypeInfo {
            length,
            elem_type,
        }))))
    }

    pub fn for_function(inputs: Vec<Type>, output: Type) -> Type {
        Type::basic(BasicType::Function(Arc::new(Box::new(FunctionTypeInfo {
            inputs,
            output,
        }))))
    }

    pub fn void() -> Type {
        Type::basic(BasicType::Void)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for _ in 0..self.pointer_depth {
            f.write_str("*")?;
        }
        write!(f, "{:?}", self.basic_type)
    }
}
