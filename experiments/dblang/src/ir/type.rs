use std::{fmt, sync::Arc};

use crate::ir::{
    BasicType::{Enum, Struct},
    DefRef,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BasicType {
    Unresolved,
    Void,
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
    // Compound/nested types
    Struct(DefRef),
    Enum(DefRef),
    Function(Arc<Box<FunctionTypeInfo>>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Type {
    pub basic_type: BasicType,
    pub pointer_depth: u32,
}

/// The declared type of a struct field or global.
///
/// Arrays only exist as storage: no expression has an array type. An array
/// field or global evaluates to a pointer to its first element.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StorageType {
    Value(Type),
    /// `length` consecutive elements of type `elem_type`.
    Array {
        elem_type: Type,
        length: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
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

#[cfg(test)]
mod tests {
    use crate::ir::{Def, DefKind, Program, StructDef};

    use super::*;

    #[test]
    fn type_equality() {
        let i32_type = Type::basic(BasicType::I32);
        let i32_ptr = Type {
            basic_type: BasicType::I32,
            pointer_depth: 1,
        };
        assert_eq!(i32_type, Type::basic(BasicType::I32));
        assert_ne!(i32_type, Type::basic(BasicType::U32));
        assert_ne!(i32_type, i32_ptr);

        // Compound types compare by structure, not by allocation.
        let func = Type::for_function(vec![i32_type.clone()], Type::void());
        assert_eq!(
            func,
            Type::for_function(vec![i32_type.clone()], Type::void())
        );
        assert_ne!(func, Type::for_function(vec![i32_ptr], Type::void()));
        assert_ne!(func, Type::for_function(vec![i32_type.clone()], i32_type));
    }

    #[test]
    fn structs_compare_by_definition() {
        let mut program = Program::new();
        let source_file = program.add_source_file("test.db");
        let mut add_struct = |name: &str| {
            program.add_def(Def {
                name: name.to_string(),
                source_file,
                kind: DefKind::Struct(StructDef { fields: Vec::new() }),
            })
        };
        let a = add_struct("A");
        let b = add_struct("B");
        assert_eq!(Type::for_struct(a), Type::for_struct(a));
        assert_ne!(Type::for_struct(a), Type::for_struct(b));
    }
}
