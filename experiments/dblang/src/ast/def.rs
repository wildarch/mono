use crate::ast::{BlockRef, Loc, RegionContext, StorageType, Type, Value, intern::IStr};

#[derive(Debug)]
pub struct Def {
    pub loc: Loc,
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
    pub param_types: Vec<Type>,
    pub return_type: Type,
    pub region: RegionContext,
    pub entry_block: BlockRef,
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
