//! Untyped AST. Names are not resolved, and types are not checked.
//!
//! Expressions and statements are ops, defined in `ops.py`.

// TODO: represent a source file: its imports (path and loc) and its definitions.

pub mod def;
mod generated;
pub mod intern;
pub mod lexer;
pub mod loc;
pub mod packed;
pub mod parser;
pub mod r#type;

use std::fmt;

pub use generated::*;
pub use intern::{IBytes, IStr};
pub use loc::Loc;
pub use packed::List;
use packed::Packed;
pub use r#type::{LocType, StorageType, Type};

/// Refers to an op by its byte offset into the `data` of a `RegionContext`.
///
/// Only meaningful for the region that it was created by.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Value(u32);

impl Value {
    /// Represents the absence of a value in packed storage.
    const NONE: Value = Value(u32::MAX);
}

/// Context for a code region with expressions and/or statements.
///
/// The ops form a tree: operands are child ops, and a `Block` op lists its
/// statements. Children are always stored before their parent.
#[derive(Default)]
pub struct RegionContext {
    /// All ops, packed and stored unaligned. The layout of an op is:
    /// - tag: u8, identifies the kind of op
    /// - loc: Loc, the full source range
    /// - the fields of the op, in the order of `ops.py`
    ///
    /// Unaligned reads are just as fast as aligned ones on modern x86, see:
    /// https://lemire.me/blog/2012/05/31/data-alignment-for-speed-myth-or-reality/
    data: Vec<u8>,
}

const LOC_OFFSET: usize = u8::SIZE;
const HEADER_SIZE: usize = LOC_OFFSET + Loc::SIZE;

impl RegionContext {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn op(&self, value: Value) -> Operation<'_> {
        Operation {
            region: self,
            offset: value.0,
        }
    }

    /// All ops, in the order in which they were built.
    pub fn ops(&self) -> impl Iterator<Item = (Value, Operation<'_>)> {
        let mut offset = 0;
        std::iter::from_fn(move || {
            if offset == self.data.len() {
                return None;
            }
            let value = Value(offset as u32);
            let op = self.op(value);
            offset += op.packed_size();
            Some((value, op))
        })
    }

    /// Writes the header of a new op. The caller must write its fields.
    fn start_op(&mut self, tag: u8, loc: Loc) -> Value {
        let value = u32::try_from(self.data.len())
            .ok()
            .map(Value)
            .filter(|&v| v != Value::NONE)
            .expect("region is too large");
        tag.write(&mut self.data);
        loc.write(&mut self.data);
        value
    }
}

impl fmt::Debug for RegionContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.ops().map(|(value, op)| (value, op.kind())))
            .finish()
    }
}

/// Handle to an op in packed storage.
///
/// Borrows the region, so no ops can be added while a handle exists.
#[derive(Copy, Clone)]
pub struct Operation<'a> {
    region: &'a RegionContext,
    offset: u32,
}

impl<'a> Operation<'a> {
    pub fn loc(&self) -> Loc {
        self.read(LOC_OFFSET)
    }

    fn tag(&self) -> u8 {
        self.read(0)
    }

    fn bytes_at(&self, field_offset: usize) -> &'a [u8] {
        &self.region.data[self.offset as usize + field_offset..]
    }

    fn read<T: Packed>(&self, field_offset: usize) -> T {
        T::read(self.bytes_at(field_offset))
    }

    fn read_list<T: Packed>(&self, field_offset: usize) -> List<'a, T> {
        List::read(self.bytes_at(field_offset))
    }
}

impl fmt::Debug for Operation<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Operation")
            .field("loc", &self.loc())
            .field("kind", &self.kind())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::{intern::StringInterner, r#type::BasicType, *};

    fn loc(start: u32) -> Loc {
        Loc {
            start,
            end: start + 1,
        }
    }

    fn typ(basic_type: BasicType, pointer_depth: u32) -> Type {
        Type {
            basic_type,
            pointer_depth,
        }
    }

    fn named(import: Option<IStr>, name: IStr) -> BasicType {
        BasicType::Named { import, name }
    }

    /// Ops of different sizes are found again, with their fields and locs.
    #[test]
    fn walk_ops() {
        let mut strings = StringInterner::new();
        let (f, x) = (strings.get_or_intern("f"), strings.get_or_intern("x"));
        let x_ptr = typ(named(None, x), 1);
        let mut r = RegionContext::new();

        // { let x: *x = f(-1, "a"); let x = null; return; }
        let callee = r.build_name(loc(0), f);
        let one = r.build_i32_lit(loc(1), 1);
        let neg = r.build_neg(loc(2), one);
        let bytes = strings.get_or_intern_bytes(b"a\0");
        let string = r.build_string_lit(loc(3), bytes);
        let call = r.build_call(loc(4), callee, &[neg, string]);
        let let_typed = r.build_let(loc(5), x, Some(x_ptr), call);
        let null = r.build_null_lit(loc(6));
        let let_untyped = r.build_let(loc(7), x, None, null);
        let ret = r.build_return(loc(8), None);
        let block = r.build_block(loc(9), &[let_typed, let_untyped, ret]);

        let expected = [
            callee,
            one,
            neg,
            string,
            call,
            let_typed,
            null,
            let_untyped,
            ret,
            block,
        ];
        assert_eq!(r.ops().map(|(v, _)| v).collect::<Vec<_>>(), expected);
        for (i, (_, op)) in r.ops().enumerate() {
            assert_eq!(op.loc(), loc(i as u32));
        }

        let OpKind::Block(b) = r.op(block).kind() else {
            panic!("expected a block");
        };
        assert_eq!(
            b.stmts().iter().collect::<Vec<_>>(),
            [let_typed, let_untyped, ret]
        );
        let OpKind::Let(l) = r.op(let_typed).kind() else {
            panic!("expected a let");
        };
        assert_eq!(l.name(), x);
        assert_eq!(l.typ(), Some(x_ptr));
        assert_eq!(l.init(), call);
        let OpKind::Let(l) = r.op(let_untyped).kind() else {
            panic!("expected a let");
        };
        assert_eq!((l.typ(), l.init()), (None, null));
        let OpKind::Call(c) = r.op(call).kind() else {
            panic!("expected a call");
        };
        assert_eq!(c.callee(), callee);
        assert_eq!(c.args().len(), 2);
        assert_eq!((c.args().get(1), c.args().get(2)), (Some(string), None));
        let OpKind::StringLit(s) = r.op(string).kind() else {
            panic!("expected a string");
        };
        assert_eq!(s.bytes(), bytes);
    }

    #[test]
    fn packed_sizes() {
        let mut r = RegionContext::new();
        let a = r.build_i32_lit(loc(0), i32::MAX);
        assert_eq!(r.op(a).packed_size(), 13);
        let add = r.build_add(loc(1), a, a);
        assert_eq!(r.op(add).packed_size(), 17);
        assert_eq!(r.data.len(), 30);
    }

    #[test]
    fn literals() {
        let mut r = RegionContext::new();
        r.build_i64_lit(loc(0), i64::MAX);
        r.build_u64_lit(loc(0), u64::MAX);
        r.build_float_lit(loc(0), 1.5);
        r.build_char_lit(loc(0), 255);
        r.build_bool_lit(loc(0), true);
        let bytes = StringInterner::new().get_or_intern_bytes(b"\0");
        r.build_string_lit(loc(0), bytes);
        let kinds: Vec<_> = r.ops().map(|(_, op)| format!("{:?}", op.kind())).collect();
        assert_eq!(
            kinds,
            [
                "I64Lit(I64LitOp { value: 9223372036854775807 })",
                "U64Lit(U64LitOp { value: 18446744073709551615 })",
                "FloatLit(FloatLitOp { value: 1.5 })",
                "CharLit(CharLitOp { value: 255 })",
                "BoolLit(BoolLitOp { value: true })",
                "StringLit(StringLitOp { bytes: IBytes(0) })",
            ]
        );
    }

    #[test]
    fn types() {
        let mut strings = StringInterner::new();
        let mut functions = r#type::ComplexTypeStorage::new();
        let (a, b) = (strings.get_or_intern("a"), strings.get_or_intern("b"));
        functions.get_or_intern_func(&r#type::FunctionTypeInfo {
            inputs: Box::new([]),
            output: None,
        });
        let function = functions.get_or_intern_func(&r#type::FunctionTypeInfo {
            inputs: Box::new([typ(BasicType::I32, 0)]),
            output: None,
        });
        let basic_types = [
            BasicType::Bool,
            BasicType::I8,
            BasicType::I16,
            BasicType::I32,
            BasicType::I64,
            BasicType::I128,
            BasicType::Isize,
            BasicType::U8,
            BasicType::U16,
            BasicType::U32,
            BasicType::U64,
            BasicType::U128,
            BasicType::Usize,
            BasicType::F32,
            BasicType::F64,
            BasicType::Void,
            named(None, b),
            named(Some(a), b),
            named(Some(b), a),
            BasicType::Function(function),
        ];
        for (depth, basic_type) in basic_types.into_iter().enumerate() {
            let t = typ(basic_type, depth as u32);
            let mut r = RegionContext::new();
            let op = r.build_size_of(loc(0), t);
            let OpKind::SizeOf(s) = r.op(op).kind() else {
                panic!("expected a sizeof");
            };
            assert_eq!(s.typ(), t);
        }
    }
}
