# IR Operations
The set of IR operations needed to represent everything defined by [syntax.md](../../syntax.md).

The IR in `src/ir/` uses SSA values, structured control flow with regions, and memory-based locals where lvalues are addresses.
The ops and their fields are defined in `src/ir/ops.py`, which generates `OpKind` and the op builders in `src/ir/generated.rs`.
Each region of an op is a single block, referred to by a `BlockRef`.

## Source Locations
**An op's `Loc` spans all tokens that contribute to the op, including those of its inputs.**
It runs from the start of the first such token to the end of the last; `end` is exclusive, so it points just past the last token.
In `a + b * c`, the `Mul` covers `b * c` and the `Add` covers `a + b * c`, not just the `+`.

**An op with no tokens of its own gets the span of the construct it comes from.**
An implicit `Cast` covers the converted expression.
The `Alloca` for a `let`, and the constant used as its size, cover the whole `let` statement.
The `Param`, `Alloca`, size constant and `Store` for a parameter cover its declaration, `name: Type`.

## Values and Constants
| Op | Covers |
|---|---|
| `Const` (value) | every literal and enum value, see below |
| `DefAddr` (def), for a global; result type `*T` | a `DefRef` that names a `global`; reads and writes go through `Load`/`Store`. For a global declared as `[T; N]`, the result is the value of the expression: a `*T` to the first element, without a `Load`. |
| `DefAddr` (def), for a function | `&f`, where `f` names a `func`; the result type is the function pointer type `*func(...)` |
| `ConstRef` (def) | a `DefRef` that names a `const`; the result is its value |
| `SizeOf` / `AlignOf` (type) | `sizeof(T)` / `alignof(T)`, with result type `usize` |

The value of a `Const` op is a `Const` from `src/ir/mod.rs`:

| Value | Covers |
|---|---|
| `Bool`, and one variant per integer type | `true`/`false`, `int_lit`, `char_lit` (a `U8`), enum values (a `U32`, with the enum as result type) |
| `F64`, `F32` | `float_lit`, which always has type `f64`; an `F32` only occurs as the zero in a truth test, or as the result of evaluating a constant |
| `Bytes` | `string_lit`: the result is the address of static byte data, with type `*u8` |
| `Null` | `null`, with result type `*void` and a `Cast` where it is converted to another pointer type; the null pointer that a `*T` is compared to in truth tests, directly with result type `*T` |

A local `DefRef` or parameter produces no op.
It refers to the `Alloca` result of the variable or parameter.

## Memory and Addresses (lvalues)
| Op | Covers |
|---|---|
| `Alloca` (size; result type `*T`) | each `let` and each parameter; the elements of array literals; temporaries for struct literals and rvalue structs |
| `Load` / `Store` | reading an lvalue, `=`, the read-modify-write of compound assignment, `++`/`--`, unary `*` in rvalue position. Must also work on structs, including their array fields. There are no array values to load or store. |
| `FieldPtr` (ptr, field index; result type `*T`) | `e.f` on an lvalue; `e->f` is `FieldPtr(Load e)`. For a field declared as `[T; N]`, the result is the value of the expression: a `*T` to the first element, without a `Load`. |
| `ElemPtr` (ptr, index) | `e[i]` (≡ `*(e + i)`) and pointer `+`/`-` integer. `ptr` is the value of a pointer expression `*T`, and the result has the same type. |
| `PtrDiff` | `p - q` |
| `Alloca`, `Store`, `FieldPtr`, then `Load` | `.f` on an rvalue struct, e.g. `make_point().x`, which is spilled to a temporary. For an array field there is no `Load`. |

**No op has an array as its result or operand, and there is no pointer to an array.**
`[T; N]` only occurs in the declaration of a struct field or global, and an array is always represented by a `*T` to its first element.
`s.buf[i]` is therefore the address `ElemPtr(FieldPtr(s, buf), i)`, followed by a `Load` or `Store` if the element is read or written.

An array field of an rvalue struct needs an address, so `make_page().buf` stores the struct in a temporary `Alloca` and takes the `FieldPtr` of that.
If the struct is a constant, the `FieldPtr` is based on the address of the constant in static memory instead.

Unary `&` on an lvalue produces no op, because the lvalue already is an address.
`&f` on a function is a `DefAddr`.

**`Alloca`'s `size` is a `usize` element count, not a byte count.**
The result type is always a pointer `*T`, and `Alloca` reserves enough stack space for `size` elements of its pointee type `T`.
A `let` of type `T` is an `Alloca` with result type `*T` and size 1.
The elements of an array literal are an `Alloca` with result type `*T` and the number of elements as its size.
`let p = [1, 2, 3]` therefore has two `Alloca`s: one of type `*i32` and size 3 for the elements, and one of type `**i32` and size 1 for `p`.

**All `Alloca`s, including those for temporaries, are placed in the function's entry block**, regardless of where the `let` appears.
The initializing `Store` stays at the position of the `let`.
A parameter is lowered like a `let` at the start of the function: an `Alloca`, and a `Store` of its `Param` value in the entry block.
Each `let` and each array literal therefore has one stack slot per function call, reused across loop iterations.
A pointer to a local must not be used after its scope ends, and a pointer to an array literal not after the end of its enclosing block.

## Aggregate Construction
| Op | Covers |
|---|---|
| `Alloca`, n× `FieldPtr`/`Store`, then `Load` | `S { x: e1, y: e2 }`, for all fields in declaration order |
| `Alloca`, n× `ElemPtr`/`Store` | `[a, b, c]`; the value is the `Alloca` result |
| `Alloca`, `ArrayFill` (ptr, value, constant count) | `[e; N]`; the value is the `Alloca` result. `ArrayFill` stores `value` in `count` consecutive elements starting at `ptr`, and has no result. |

There is no op that creates a struct from its field values, because an array field has no value that could be an operand.

An array literal that initializes an array field has no `Alloca` of its own.
Its elements are converted to the element type of the field, and stored with `ElemPtr`/`Store` or `ArrayFill` through the `FieldPtr` of the field.

**All operands of a literal are evaluated before the first `Store`.**
The `Alloca` is reused when the literal is evaluated again, so in `for (let p = [1, 2]; c; p = [p[1], p[0]])` the elements can still read the memory that the literal is about to overwrite.

## Arithmetic, Bitwise and Comparison
The operand type decides between signed, unsigned and float behavior; there are no separate ops for these.

- `Neg` (unary `-`) and `BitNot` (`~`).
  Unary `+` produces no op, apart from integer promotion.
  `!e` becomes `Cmp Eq e, 0`, with a zero of the type of `e`; for a pointer `p`, `!p` becomes `Cmp Eq p, null`.
  Other truth tests (`if (p)`, `&&`, loop conditions, ...) use `Cmp Ne` in the same way.
  A value that is already `bool` needs no `Cmp Ne`.
- `Mul`, `Div`, `Rem` (`*` `/` `%`).
  `Rem` has no float variant.
- `Add`, `Sub`, `ShiftLeft`, `ShiftRight` (an arithmetic shift for signed types, a logical shift for unsigned types).
- `Cmp` with a `Comparator`: `Eq Ne Lt Le Gt Ge`.
  It also accepts pointers, and enums for `Eq` and `Ne`.
- `BitAnd`, `BitXor`, `BitOr` as **bitwise** ops only.
  `&&` and `||` must not lower to these (see [Calls and Expression-Level Control Flow](#calls-and-expression-level-control-flow)).
- `Cast`, from the type of its input to its result type: one op for explicit `cast<T>(e)` and every implicit conversion that C semantics bring in (integer promotions, usual arithmetic conversions).
  It can be split later into trunc/ext/int↔float/ptr↔int.
  A cast to or from an enum treats the enum as a `u32`.

## Calls and Expression-Level Control Flow
| Op | Covers |
|---|---|
| `Call` (direct, def) | `f(args)`, `c::f(args)`, `S::f(args)`; `x.f(args)` with the address of `x` as the first argument; `p->f(args)` with the value of `p` as the first argument |
| `CallIndirect` (callee value) | calling an expression of type `*func(...)` |
| `If` with a result + `Yield` terminator | `a ? b : c`, `a && b`, `a \|\| b` |

`&&`, `||` and `?:` must short-circuit because operands can be calls, so a `SELECT` op is not enough to express them.

## Statements and Structured Control Flow
| Op | Covers |
|---|---|
| `If` (cond; then-region, else-region) | `if`/`else`, `else if` (nested `If` inside the else-region) |
| `Loop` with separate cond, body and step regions, plus a `test_first` flag | `while`, `do … while`, `for` |
| `If` chain (no dedicated op) | `switch` |
| `Break` (innermost enclosing loop) | `break` |
| `Continue` (innermost enclosing loop) | `continue` |
| `Return` (0 or 1 operand) | `return`, `return e` |
| `Yield` | terminator for value-producing regions (the loop cond, `If` with results) |

Non-obvious requirements:
- **Loops need a separate step region** because `continue` in a `for` must still run the step clause.
  A single `Loop { body }` with an `If … Break` at the top would skip the step.
- **`Break` and `Continue` have no operands: both act on the innermost enclosing `Loop`.**
  There is no labeled `break`, and `switch` is not a target, so the nesting alone determines the loop, even when the `break` sits inside several nested `If`s.
  They can only appear in a loop's body region, because expressions and the `for` step clause cannot contain them.
- **`If` produces a result through `Yield`.**
  An `If` whose result type is not `void` ends both regions with `Yield v`, and `v` becomes the `If`'s result.
  A statement-level `If` has result type `void`, and its regions do not yield.
- **Both regions of an `If` continue with the op that follows the `If`.**
  This happens when a region reaches its end or its `Yield`, and needs no explicit jump.
  A region that ends in `Return`, `Break` or `Continue` does not continue there.
- **A `void` function that can reach the end of its body gets a `Return` without an operand there.**
  It covers the closing `}` of the body.
  A non-`void` function never reaches its end, which is checked when it is parsed, so it needs no such `Return`: its entry block can end with e.g. an `If` whose regions both end in `Return`.
- **`switch` has no fallthrough, so it behaves like a nested `if`.**
  Each case runs only its own block and then continues after the `switch`, so each case lowers to its own `If` region.
  `switch (x) { case 1: case 2: { A } default: { B } }` lowers to `If (x == 1 || x == 2) { A } else { B }`; a `default` that is not last still becomes the final `else`.
  `switch` is therefore not a break target: `break` and `continue` inside a case act on the enclosing loop, as they would inside an `if`.

## Definition Level (not ops)
- `func`: a region whose entry block starts by reading each parameter with a `Param` (parameter index) op and storing it in its `Alloca`.
- `const`: a region, and the value in it that is the value of the constant. It is evaluated at compile time.
  An `Alloca` for an array literal in this region becomes static memory, and so does the temporary of a struct literal.
  A constant expression can only store to this memory to fill it, and only load from it or from string literals.
- `global`: a storage type only (a type or `[T; N]`), with no initializer, matching the spec.
- `struct`, `enum` and `alias`: type-level, defined in `src/ir/def.rs`.
  Each struct field has a storage type, like a `global`.

Several places need a **constant evaluator** over this IR (or over the AST): `const` values, enum `= Expr`, the size in `[T; N]`, the count in `[e; N]`, and `case` labels.
It is a small interpreter over the IR ops of a region, which reports an error for any op that [Constant Expressions](../../const.md) does not allow: `Call`, a `Load` that is not from a literal, or an op that inspects an address.
Its values are numbers, structs, arrays, and addresses: a base (a string or array literal, a global or a function) plus an offset.
Without calls there are no loops, so evaluation always ends.
