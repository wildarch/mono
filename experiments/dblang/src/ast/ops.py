#!/usr/bin/env python3
"""Generates src/ast/generated.rs: the OpKind enum, the <Name>Op handles and the build_* methods.

The ops cover the statements and expressions of syntax.md, without any type information.
Parentheses have no op: they only affect how the tree is built.
"""
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class OpField:
    name: str
    type: str  # must implement Packed
    nary: bool = False  # stored inline, so only the last field can be nary


@dataclass
class Op:
    name: str
    fields: list[OpField] = field(default_factory=list)

    def __post_init__(self):
        assert not any(f.nary for f in self.fields[:-1]), \
            f"{self.name}: only the last field can be nary"


def unop(name):
    return Op(name, [OpField("input", "Value")])


def binop(name):
    return Op(name, [
        OpField("lhs", "Value"),
        OpField("rhs", "Value"),
    ])


def assign_op(name):
    return Op(name, [
        OpField("target", "Value"),
        OpField("value", "Value"),
    ])


STATEMENTS = [
    # An expression statement has no op of its own: the expression is listed in the block.
    Op("Block", [
        OpField("stmts", "Value", nary=True),
    ]),
    Op("Let", [
        OpField("name", "IStr"),
        OpField("typ", "Option<Type>"),
        OpField("init", "Value"),
    ]),
    assign_op("Assign"),
    assign_op("MulAssign"),
    assign_op("DivAssign"),
    assign_op("RemAssign"),
    assign_op("AddAssign"),
    assign_op("SubAssign"),
    assign_op("ShiftLeftAssign"),
    assign_op("ShiftRightAssign"),
    assign_op("BitAndAssign"),
    assign_op("BitXorAssign"),
    assign_op("BitOrAssign"),
    Op("Increment", [
        OpField("target", "Value"),
    ]),
    Op("Decrement", [
        OpField("target", "Value"),
    ]),
    Op("If", [
        OpField("cond", "Value"),
        OpField("if_branch", "Value"),  # Block
        OpField("else_branch", "Option<Value>"),  # Block or If
    ]),
    Op("Switch", [
        OpField("value", "Value"),
        OpField("cases", "Value", nary=True),  # SwitchCase
    ]),
    Op("SwitchCase", [
        OpField("body", "Value"),  # Block
        OpField("labels", "Value", nary=True),  # the expression of a `case`, or DefaultLabel
    ]),
    Op("DefaultLabel"),
    Op("While", [
        OpField("cond", "Value"),
        OpField("body", "Value"),  # Block
    ]),
    Op("DoWhile", [
        OpField("body", "Value"),  # Block
        OpField("cond", "Value"),
    ]),
    Op("For", [
        OpField("init", "Option<Value>"),
        OpField("cond", "Option<Value>"),
        OpField("step", "Option<Value>"),
        OpField("body", "Value"),  # Block
    ]),
    Op("Return", [
        OpField("val", "Option<Value>"),
    ]),
    Op("Break"),
    Op("Continue"),
]

EXPRESSIONS = [
    # A DefRef of a single identifier, the only one that can refer to a local.
    Op("Name", [
        OpField("name", "IStr"),
    ]),
    # A DefRef of at least two identifiers.
    Op("Path", [
        OpField("segments", "IStr", nary=True),
    ]),

    # Literals. An integer literal has the first of these types that fits its value.
    Op("I32Lit", [
        OpField("value", "i32"),
    ]),
    Op("I64Lit", [
        OpField("value", "i64"),
    ]),
    Op("U64Lit", [
        OpField("value", "u64"),
    ]),
    Op("FloatLit", [
        OpField("value", "f64"),
    ]),
    Op("CharLit", [
        OpField("value", "u8"),
    ]),
    Op("BoolLit", [
        OpField("value", "bool"),
    ]),
    Op("StringLit", [
        OpField("bytes", "u8", nary=True),  # decoded, including the zero byte at the end
    ]),
    Op("NullLit"),
    Op("StructLit", [
        OpField("struct_name", "Value"),  # Name or Path
        OpField("inits", "Value", nary=True),  # FieldInit
    ]),
    Op("FieldInit", [
        OpField("name", "IStr"),
        OpField("value", "Value"),
    ]),
    Op("ArrayLit", [
        OpField("elems", "Value", nary=True),
    ]),
    Op("ArrayRepeat", [
        OpField("elem", "Value"),
        OpField("count", "Value"),
    ]),

    Op("Cast", [
        OpField("typ", "Type"),
        OpField("input", "Value"),
    ]),
    Op("SizeOf", [
        OpField("typ", "Type"),
    ]),
    Op("AlignOf", [
        OpField("typ", "Type"),
    ]),

    Op("Index", [
        OpField("base", "Value"),
        OpField("index", "Value"),
    ]),
    Op("Call", [
        OpField("callee", "Value"),
        OpField("args", "Value", nary=True),
    ]),
    Op("Member", [
        OpField("base", "Value"),
        OpField("name", "IStr"),
    ]),  # base.name
    Op("PtrMember", [
        OpField("base", "Value"),
        OpField("name", "IStr"),
    ]),  # base->name

    unop("AddrOf"),
    unop("Deref"),
    unop("Plus"),
    unop("Neg"),
    unop("BitNot"),
    unop("Not"),

    binop("Mul"),
    binop("Div"),
    binop("Rem"),
    binop("Add"),
    binop("Sub"),
    binop("ShiftLeft"),
    binop("ShiftRight"),
    binop("Lt"),
    binop("Gt"),
    binop("Le"),
    binop("Ge"),
    binop("Eq"),
    binop("Ne"),
    binop("BitAnd"),
    binop("BitXor"),
    binop("BitOr"),
    binop("And"),
    binop("Or"),
    Op("Conditional", [
        OpField("cond", "Value"),
        OpField("if_true", "Value"),
        OpField("if_false", "Value"),
    ]),
]

OPS = STATEMENTS + EXPRESSIONS
assert len(OPS) <= 256, "the tag of an op is a u8"
assert len({op.name for op in OPS}) == len(OPS), "duplicate op name"


def snake_case(name):
    return "".join(
        f"_{c.lower()}" if c.isupper() and i > 0 else c.lower()
        for i, c in enumerate(name)
    )


def write_kind_enum(out):
    print("#[derive(Copy, Clone, Debug)]", file=out)
    print("pub enum OpKind<'a> {", file=out)
    for op in OPS:
        payload = f"({op.name}Op<'a>)" if op.fields else ""
        print(f"    {op.name}{payload},", file=out)
    print("}", file=out)


def write_tags(out):
    print("\n/// The first byte of every op.", file=out)
    print("mod tag {", file=out)
    for i, op in enumerate(OPS):
        print(f"    pub const {snake_case(op.name).upper()}: u8 = {i};", file=out)
    print("}", file=out)


def write_operation_impl(out):
    print("\nimpl<'a> Operation<'a> {", file=out)
    print("    pub fn kind(&self) -> OpKind<'a> {", file=out)
    print("        match self.tag() {", file=out)
    for op in OPS:
        payload = f"({op.name}Op(*self))" if op.fields else ""
        print(f"            tag::{snake_case(op.name).upper()} => OpKind::{op.name}{payload},",
              file=out)
    print('            t => panic!("invalid op tag {t}"),', file=out)
    print("        }", file=out)
    print("    }", file=out)

    print("\n    /// The number of bytes that the op takes up.", file=out)
    print("    pub(super) fn packed_size(&self) -> usize {", file=out)
    print("        match self.kind() {", file=out)
    for op in OPS:
        if not op.fields:
            print(f"            OpKind::{op.name} => HEADER_SIZE,", file=out)
            continue
        last = op.fields[-1]
        size = (f"op.{last.name}().packed_size()" if last.nary
                else f"<{last.type} as Packed>::SIZE")
        print(f"            OpKind::{op.name}({'op' if last.nary else '_'}) => "
              f"{op.name}Op::{last.name.upper()} + {size},", file=out)
    print("        }", file=out)
    print("    }", file=out)
    print("}", file=out)


def write_op_handles(out):
    for op in OPS:
        if not op.fields:
            continue
        print("\n#[derive(Copy, Clone)]", file=out)
        print(f"pub struct {op.name}Op<'a>(Operation<'a>);", file=out)

        print(f"\nimpl<'a> {op.name}Op<'a> {{", file=out)
        offset = "HEADER_SIZE"
        for f in op.fields:
            print(f"    const {f.name.upper()}: usize = {offset};", file=out)
            offset = f"Self::{f.name.upper()} + <{f.type} as Packed>::SIZE"
        for f in op.fields:
            typ = f"List<'a, {f.type}>" if f.nary else f.type
            read = "read_list" if f.nary else "read"
            print(f"\n    pub fn {f.name}(&self) -> {typ} {{", file=out)
            print(f"        self.0.{read}(Self::{f.name.upper()})", file=out)
            print("    }", file=out)
        print("}", file=out)

        print(f"\nimpl fmt::Debug for {op.name}Op<'_> {{", file=out)
        print("    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {", file=out)
        fields = "".join(f'.field("{f.name}", &self.{f.name}())' for f in op.fields)
        print(f'        f.debug_struct("{op.name}Op"){fields}.finish()', file=out)
        print("    }", file=out)
        print("}", file=out)


def write_builder_impl(out):
    print("\nimpl RegionContext {", file=out)
    for i, op in enumerate(OPS):
        if i > 0:
            print("", file=out)
        params = ["&mut self", "loc: Loc"]
        params += [f"{f.name}: {f'&[{f.type}]' if f.nary else f.type}" for f in op.fields]
        print(f"    pub fn build_{snake_case(op.name)}({', '.join(params)}) -> Value {{",
              file=out)
        start = f"self.start_op(tag::{snake_case(op.name).upper()}, loc)"
        if op.fields:
            print(f"        let op = {start};", file=out)
            for f in op.fields:
                if f.nary:
                    print(f"        List::write({f.name}, &mut self.data);", file=out)
                else:
                    print(f"        {f.name}.write(&mut self.data);", file=out)
            print("        op", file=out)
        else:
            print(f"        {start}", file=out)
        print("    }", file=out)
    print("}", file=out)


def write_gen(out):
    print("// Generated by ops.py. Do not edit.", file=out)
    print("use super::*;", file=out)
    print("", file=out)
    write_kind_enum(out)
    write_tags(out)
    write_operation_impl(out)
    write_op_handles(out)
    write_builder_impl(out)


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent / "generated.rs"
    with open(out_path, "w") as out:
        write_gen(out)
    subprocess.run(["rustfmt", "--edition", "2024", str(out_path)], check=True)
