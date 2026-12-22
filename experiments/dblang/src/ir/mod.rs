mod def;
mod generated;
mod loc;
mod r#type;

use std::collections::HashMap;

pub use def::*;
pub use generated::*;
pub use loc::*;
pub use r#type::*;

#[derive(Clone, Copy, Debug)]
pub struct Value {
    offset: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct BlockRef {
    offset: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefRef {
    offset: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct LocRef {
    offset: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum Comparator {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug)]
pub struct LoopFlags {
    /// Evaluate cond before the first iteration (`while`, `for`) rather than after it (`do … while`).
    pub test_first: bool,
}

#[derive(Debug)]
pub struct Operation {
    // TODO: loc
    pub loc: LocRef,
    pub result_type: Type,
    pub kind: OpKind,
}

#[derive(Debug)]
pub struct Block {
    ops: Vec<Value>,
}

// TODO: Copy if bytes becomes an offset into data
#[derive(Clone, Debug)]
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
    Bytes(Vec<u8>),
    /// The null pointer. The op's result type is the pointer type `*T`.
    Null,
}

#[derive(Debug)]
pub struct SourceFile {
    filename: String,
    /// The definitions in this file, by name. Member functions are named `S::f`.
    name_to_def: HashMap<String, DefRef>,
    /// The files imported by this file, by the name of the import.
    imports: HashMap<String, SourceFileRef>,
}

/// Context for a full program
#[derive(Debug)]
pub struct Program {
    source_files: Vec<SourceFile>,
    defs: Vec<Def>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceFileRef {
    offset: u32,
}

impl Program {
    pub fn new() -> Program {
        Program {
            source_files: Vec::new(),
            defs: Vec::new(),
        }
    }

    pub fn add_source_file(&mut self, filename: &str) -> SourceFileRef {
        let offset = self.source_files.len() as u32;
        self.source_files.push(SourceFile {
            filename: filename.to_string(),
            name_to_def: HashMap::new(),
            imports: HashMap::new(),
        });
        SourceFileRef { offset }
    }

    pub fn filename(&self, file: SourceFileRef) -> &str {
        &self.source_files[file.offset as usize].filename
    }

    /// Formats the start of `loc` as `file:line:column`, or only the file if the position is unknown.
    pub fn format_loc(&self, loc: &Loc) -> String {
        let filename = self.filename(loc.source_file);
        if loc.start.line == 0 {
            return filename.to_string();
        }
        format!("{filename}:{}:{}", loc.start.line, loc.start.column)
    }

    /// Makes the definitions of `imported` available in `file` as `name::...`.
    pub fn add_import(&mut self, file: SourceFileRef, name: &str, imported: SourceFileRef) {
        self.source_files[file.offset as usize]
            .imports
            .insert(name.to_string(), imported);
    }

    /// The file that is imported by `file` under `name`.
    pub fn lookup_import(&self, file: SourceFileRef, name: &str) -> Option<SourceFileRef> {
        self.source_files[file.offset as usize]
            .imports
            .get(name)
            .copied()
    }

    /// Adds a definition to the file `def.source_file`.
    pub fn add_def(&mut self, def: Def) -> DefRef {
        let defref = self.next_def_ref();
        self.source_files[def.source_file.offset as usize]
            .name_to_def
            .insert(def.name.clone(), defref);
        self.defs.push(def);
        defref
    }

    /// The reference that the next call to `add_def` will return.
    ///
    /// This allows a definition to refer to itself before it is added.
    pub fn next_def_ref(&self) -> DefRef {
        DefRef {
            offset: self.defs.len() as u32,
        }
    }

    /// Finds a definition in `file` itself, not in its imports.
    pub fn lookup_def(&self, file: SourceFileRef, name: &str) -> Option<DefRef> {
        self.source_files[file.offset as usize]
            .name_to_def
            .get(name)
            .copied()
    }

    pub fn def(&self, def: DefRef) -> &Def {
        &self.defs[def.offset as usize]
    }

    /// Mutable access to a definition, e.g. to fill in its body after all declarations are parsed.
    ///
    /// The name and source file must not be changed, because `lookup_def` would still use the old ones.
    pub fn def_mut(&mut self, def: DefRef) -> &mut Def {
        &mut self.defs[def.offset as usize]
    }

    /// All definitions, in the order in which they were added.
    pub fn defs(&self) -> impl Iterator<Item = &Def> {
        self.defs.iter()
    }
}

/// Context for an executable code region with one or more blocks of operations
#[derive(Debug)]
pub struct RegionContext {
    locs: Vec<Loc>,
    ops: Vec<Operation>,
    blocks: Vec<Block>,
}

impl RegionContext {
    pub fn new() -> RegionContext {
        RegionContext {
            locs: Vec::new(),
            ops: Vec::new(),
            blocks: Vec::new(),
        }
    }

    pub fn new_builder(&mut self) -> OpBuilder<'_> {
        OpBuilder {
            region: self,
            insertion_block: None,
        }
    }

    pub fn add_block(&mut self) -> BlockRef {
        let offset = self.blocks.len() as u32;
        self.blocks.push(Block { ops: Vec::new() });
        BlockRef { offset }
    }

    /// Prints all blocks and their operations, for debugging and tests.
    pub fn dump(&self) -> String {
        let mut out = String::new();
        for (block_idx, block) in self.blocks.iter().enumerate() {
            out += &format!("^{block_idx}:\n");
            for value in &block.ops {
                let op = &self.ops[value.offset as usize];
                if matches!(op.result_type.basic_type, BasicType::Void)
                    && op.result_type.pointer_depth == 0
                {
                    out += &format!("  {:?}\n", op.kind);
                } else {
                    out += &format!("  {value:?} = {:?} : {}\n", op.kind, op.result_type);
                }
            }
        }
        out
    }
}

pub struct OpBuilder<'a> {
    region: &'a mut RegionContext,
    insertion_block: Option<BlockRef>,
}

impl<'a> OpBuilder<'a> {
    pub fn set_insertion_block(&mut self, block: BlockRef) {
        self.insertion_block = Some(block);
    }

    pub fn insertion_block(&self) -> Option<BlockRef> {
        self.insertion_block
    }

    pub fn add_block(&mut self) -> BlockRef {
        self.region.add_block()
    }

    fn add_loc(&mut self, loc: Loc) -> LocRef {
        let offset = self.region.locs.len() as u32;
        self.region.locs.push(loc);
        LocRef { offset }
    }

    fn insert_op(&mut self, loc: Loc, result_type: Type, kind: OpKind) -> Value {
        let insert_block = self.insertion_block.expect("no insertion block");
        // insert the op
        let loc = self.add_loc(loc);
        let offset = self.region.ops.len() as u32;
        self.region.ops.push(Operation {
            loc,
            result_type,
            kind,
        });
        // place into the block
        let block = &mut self.region.blocks[insert_block.offset as usize];
        block.ops.push(Value { offset });
        Value { offset }
    }
}
