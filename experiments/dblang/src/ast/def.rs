use crate::ast::{Loc, RegionContext, StorageType, Type, Value, intern::IStr};

// TODO: move the region of enums, functions and constants here. Structs and globals
// need one too, because the length of an array is an expression.
#[derive(Debug)]
pub struct Def {
    /// The file that contains the definition, and every `Loc` inside it.
    pub source_file: IStr,
    pub loc: Loc,
    // TODO: represent the name of a member function `S::f` as two identifiers.
    pub name: IStr,
    pub kind: DefKind,
}

#[derive(Debug)]
pub enum DefKind {
    Struct(StructDef),
    Enum(EnumDef),
    Alias(AliasDef),
    Func(FuncDef),
    Const(ConstDef),
    Global(GlobalDef),
}

#[derive(Debug)]
pub struct StructField {
    pub name: IStr,
    pub field_type: StorageType,
}

#[derive(Debug)]
pub struct StructDef {
    pub fields: Vec<StructField>,
}

#[derive(Debug)]
pub struct EnumAlt {
    pub name: IStr,
    pub value: Option<Value>,
}

#[derive(Debug)]
pub struct EnumDef {
    pub alts: Vec<EnumAlt>,
    pub region: RegionContext,
}

#[derive(Debug)]
pub struct AliasDef {
    pub aliased: Type,
}

#[derive(Debug)]
pub struct FuncDef {
    // TODO: store the names of the parameters, which the body refers to.
    pub param_types: Vec<Type>,
    /// `None` if the function returns nothing, also if this is written as `-> void`.
    pub return_type: Option<Type>,
    pub region: RegionContext,
    /// A `Block` op.
    pub body: Value,
}

#[derive(Debug)]
pub struct ConstDef {
    pub typ: Type,
    pub region: RegionContext,
    /// `None` until the value expression has been parsed.
    pub value: Option<Value>,
}

#[derive(Debug)]
pub struct GlobalDef {
    pub typ: StorageType,
}
