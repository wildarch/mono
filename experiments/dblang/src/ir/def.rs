use crate::ir::{BlockRef, Const, RegionContext, SourceFileRef, Value};

pub use super::{StorageType, Type};

#[derive(Debug)]
pub struct Def {
    // TODO: loc
    pub name: String, // TODO: interned string
    /// The file that contains the definition. Names are only unique within a file.
    pub source_file: SourceFileRef,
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
    pub name: String, // intern
    pub field_type: StorageType,
}

#[derive(Debug)]
pub struct StructDef {
    pub fields: Vec<StructField>,
}

#[derive(Debug)]
pub struct EnumAlt {
    pub name: String, // intern
    /// Always a `Const::U32`.
    /// `None` until the explicit value that it depends on has been parsed.
    pub value: Option<Const>,
}

#[derive(Debug)]
pub struct EnumDef {
    pub alts: Vec<EnumAlt>,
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

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use crate::ir::{BasicType, ConstOp, InFilePos, Loc, OpKind, Program};

    use super::*;

    #[test]
    fn const_def() {
        let mut program = Program::new();
        let source_file = program.add_source_file("test.db");
        let loc = Loc {
            source_file,
            start: InFilePos::unknown(),
            end: InFilePos::unknown(),
        };

        let mut region = RegionContext::new();
        let block = region.add_block();
        let value = {
            let mut builder = region.new_builder();
            builder.set_insertion_block(block);
            builder.build_const(loc, Type::basic(BasicType::I32), Const::I32(42))
        };

        let def_ref = program.add_def(Def {
            name: "ANSWER".to_string(),
            source_file,
            kind: DefKind::Const(ConstDef {
                typ: Type::basic(BasicType::I32),
                region,
                value: Some(value),
            }),
        });

        assert_eq!(def_ref.offset, 0);
        assert_eq!(program.defs.len(), 1);

        let def = &program.defs[0];
        assert_eq!(def.name, "ANSWER");
        let DefKind::Const(const_def) = &def.kind else {
            panic!("expected a const def");
        };

        assert_eq!(const_def.region.blocks.len(), 1);
        assert_eq!(const_def.region.blocks[0].ops.len(), 1);
        assert_eq!(const_def.region.ops.len(), 1);
        let value = const_def.value.expect("expected a const value");
        assert_eq!(value.offset, 0);

        let op = &const_def.region.ops[value.offset as usize];
        assert_matches!(op.result_type.basic_type, BasicType::I32);
        assert_matches!(
            op.kind,
            OpKind::Const(ConstOp {
                value: Const::I32(42)
            })
        );
    }
}
