# DBLang Constant Expressions
Defines which expressions are *constant expressions*, and how they are evaluated.

Constness is not part of the [syntax](syntax.md): the parser accepts any expression where a constant expression is required.
A separate pass after parsing checks that these expressions are constant, and evaluates them.

A *constant expression* is an expression that can be evaluated at compile time.
The value of a constant, an explicit enum value, an array size and a `case` label must be constant expressions.
Any expression is a constant expression, unless evaluating it would:
- Call a function.
- Read a local variable or global.
  A global can still be named to compute its address, as in `&g`, `&g.f` or an array global `g`.
- Inspect an address, see below.
- Read memory that is not the memory of a string or array literal, or read it with a type other than the one it was stored with, e.g. through a pointer that was cast to another pointer type.

The operators and casts follow the same typing rules as elsewhere (see [Types and Conversions](syntax.md#types-and-conversions) and [Casts](syntax.md#casts)).
Only the operands that are evaluated must meet these rules, so `c ? a : b`, `a && b` and `a || b` can contain an operand that is not constant if it is never evaluated.
It is an error if the evaluation has undefined behavior (see [Semantics](semantics.md)): if it overflows a signed integer, divides an integer by zero, shifts by a negative or too large amount, converts a float to an integer type that it does not fit in, indexes outside an array, or dereferences `null`.

**Addresses.** The value of a constant expression is either known at compile time, or contains *addresses*:
the address of a string or array literal, a global or a function, plus an offset.
An address is only known after linking, so it can be stored, but not inspected.
The operations that are allowed on an address are:
- Storing it in a field of a struct literal, an element of an array literal, or the value of a constant.
- Adding or subtracting an integer, `p + i` and `p - i`, as long as the result stays within the same array or string, or one past its end.
- Taking the address of a field or element of the memory it points to, `&p->f` and `&p[i]`, as long as `i` stays within the array.
- Reading the memory it points to, `*p`, `p[i]` and `p->f`, if it is the address of a string or array literal.
  Where a constant expression is required, a literal is placed in static memory that is never modified, so its contents are known at compile time.

Any other operation on an address inspects it and is an error, in particular comparing it, subtracting two addresses, casting it to a type that is not a pointer type, or using it as a condition, as in `!p` or `p ? a : b`.
`null` is not an address, but it cannot be inspected either: it can only be stored.

Enum values, array sizes and `case` labels must be integers or enum values, so they never contain an address, and their value is always known at compile time.
A `case` label inside a function cannot use the function's locals, because that would read them.

```
def Point = struct { x: i32, y: i32 }
def compare = func(a: i32, b: i32) -> i32 { return a - b; }
def Table = struct { name: *u8, points: *Point, count: usize, cmp: *func(a: i32, b: i32) -> i32 }

def ORIGIN = const: Point { Point { x: 0, y: 0 } }
def TABLE = const: Table {
    Table { name: "corners", points: [ORIGIN, Point { x: 1, y: 1 }], count: 2, cmp: &compare }
}
def MASK = const: u8 { cast<u8>(1 << 3) }
def COUNT = const: usize { TABLE.count }        // 2
def SECOND_X = const: i32 { TABLE.points[1].x } // reads the array literal: 1
def LETTER = const: u8 { "abc"[1] }             // 'b'
def SECOND = const: *Point { TABLE.points + 1 } // an address, stored
def BAD = const: bool { TABLE.cmp == null }     // error: inspects an address
```
