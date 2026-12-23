use crate::ast::{Loc, LocType, RegionContext, StorageType, Type, Value, intern::IStr};

#[derive(Debug)]
pub struct Def {
    /// The file that contains the definition, and every `Loc` inside it.
    pub source_file: IStr,
    /// Span of the full definition in the source
    pub loc: Loc,
    /// The `S` of a member function `S::f`.
    pub parent: Option<IStr>,
    /// The `f` of a member function `S::f`.
    pub name: IStr,
    /// Location of the name (and parent if present) in the source
    pub name_loc: Loc,
    /// Contains every `Value` in `kind`. Always empty for an alias.
    pub region: RegionContext,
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
    /// Location of the name of the alternative and value (if present) in the source
    pub loc: Loc,
}

#[derive(Debug)]
pub struct EnumDef {
    pub alts: Vec<EnumAlt>,
}

#[derive(Debug)]
pub struct AliasDef {
    pub aliased: LocType,
}

#[derive(Debug)]
pub struct FuncParam {
    pub name: IStr,
    pub typ: Type,
    /// Location of the name and type in the source
    pub loc: Loc,
}

#[derive(Debug)]
pub struct FuncDef {
    pub params: Vec<FuncParam>,
    /// `None` if the function returns nothing, also if this is written as `-> void`.
    pub return_type: Option<LocType>,
    /// A `Block` op.
    pub body: Value,
}

#[derive(Debug)]
pub struct ConstDef {
    pub typ: LocType,
    pub value: Value,
}

#[derive(Debug)]
pub struct GlobalDef {
    pub typ: StorageType,
}
