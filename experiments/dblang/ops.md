# IR Operations
The set of IR operations needed to represent everything defined by [syntax.md](syntax.md).

The design follows the existing IR in `ir/`: SSA values, structured control flow with regions, and memory-based locals where lvalues are addresses.
Ops in **bold** are missing from `OpKind` in `ir/Operation.h`.

## Source Locations
**An op's `Loc` spans all tokens that contribute to the op, including those of its inputs.**
It runs from the start of the first such token to the end of the last; `end` is exclusive, so it points just past the last token.
In `a + b * c`, the `MUL` covers `b * c` and the `ADD` covers `a + b * c`, not just the `+`.

**An op with no tokens of its own gets the span of the construct it comes from.**
An implicit `CAST` covers the converted expression.
The `ALLOCA` for a `let`, and the constant used as its size, cover the whole `let` statement.
The `PARAM`, `ALLOCA`, size constant and `STORE` for a parameter cover its declaration, `name: Type`.

## Values and Constants
| Op | Covers |
|---|---|
| `CONST_INT` (value + type) | `int_lit`, `char_lit`, `true`/`false`, enum values (a `u32` constant, with the enum as result type), folded `sizeof`/`alignof` |
| **`CONST_FLOAT`** | `float_lit` |
| `CONST_NULL` (result type `*T`) | `null`, with result type `*void` and a `CAST` where it is converted to another pointer type; the null pointer that a `*T` is compared to in truth tests, directly with result type `*T` |
| **`CONST_STRING`** | `string_lit`: returns the address of static byte data |
| **`GLOBAL_ADDR`** (def) | a `DefRef` that names a `global`; reads and writes go through `LOAD`/`STORE` |
| `FUNC_ADDR` (def) | `&f`, where `f` names a `func`; the result type is the function pointer type `*func(...)` |
| **`CONST_REF`** (def), or inline the const's region | a `DefRef` that names a `const` |
| **`SIZEOF` / `ALIGNOF`** (type) | only needed if types can still be abstract or unresolved when the IR is built; otherwise fold to `CONST_INT` |

A local `DefRef` or parameter produces no op.
It refers to the `ALLOCA` result of the variable or parameter.

## Memory and Addresses (lvalues)
| Op | Covers |
|---|---|
| `ALLOCA` (size; result type `*T`) | each `let` and each parameter; temporaries for struct and array literals |
| `LOAD` / `STORE` | reading an lvalue, `=`, the read-modify-write of compound assignment, `++`/`--`, unary `*` in rvalue position. Must also work on aggregate types: structs, and arrays that are initialized or assigned from an array literal. |
| `FIELD_PTR` (ptr, field index) | `e.f` on an lvalue; `e->f` is `FIELD_PTR(LOAD e)` |
| **`ELEM_PTR`** (ptr, index) | `e[i]` on an array lvalue or a pointer (`p[i]` ≡ `*(p+i)`); pointer `+`/`-` integer; an array that turns into a pointer |
| **`PTR_DIFF`** | `p - q` |
| **`EXTRACT_FIELD` / `EXTRACT_ELEM`**, or spill to a temporary `ALLOCA` | `.f` or `[i]` on an rvalue aggregate, e.g. `make_point().x` or `[1, 2, 3][i]` |

**An array `a` of type `[T; N]` turns into a pointer with `ELEM_PTR(&a, 0)`**, which has result type `*T`; the array itself is not loaded.
An array that is not an lvalue needs an address first: an array literal, or an array field of an rvalue struct, is stored in a temporary `ALLOCA`.
An array constant is placed in static memory instead.

Unary `&` on an lvalue produces no op, because the lvalue already is an address.
`&f` on a function is a `FUNC_ADDR`.

**`ALLOCA`'s `size` is a `usize` element count, not a byte count.**
The result type is always a pointer `*T`, and `ALLOCA` reserves enough stack space for `size` elements of its pointee type `T`.
A `let` of type `T` is an `ALLOCA` with result type `*T` and size 1.
This includes arrays: `let a: [i32; 4]` has result type `*[i32; 4]` and size 1, not `*i32` and size 4.

**All `ALLOCA`s, including those for temporaries, are placed in the function's entry block**, regardless of where the `let` appears.
The initializing `STORE` stays at the position of the `let`.
A parameter is lowered like a `let` at the start of the function: an `ALLOCA`, and a `STORE` of its `PARAM` value in the entry block.
Each `let` therefore has one stack slot per function call, reused across loop iterations.
A pointer to a local must not be used after its scope ends.

## Aggregate Construction
| Op | Covers |
|---|---|
| **`STRUCT_CREATE`** (n operands), or `ALLOCA` + n× `FIELD_PTR`/`STORE` | `S { x: e1, y: e2 }`; the operands are all fields of the struct, in declaration order |
| **`ARRAY_CREATE`** (n operands) | `[a, b, c]` |
| **`ARRAY_SPLAT`** (value, constant count) | `[e; N]` |

## Arithmetic, Bitwise and Comparison
Signedness is decided either by the operand type or by separate ops; pick one convention.

- **`NEG`** (unary `-`) and **`BIT_NOT`** (`~`).
  Unary `+` produces no op, apart from integer promotion.
  `!e` becomes `CMP eq e, 0`, with a zero of the type of `e`; for a pointer `p`, `!p` becomes `CMP eq p, null`.
  Other truth tests (`if (p)`, `&&`, loop conditions, ...) use `CMP ne` in the same way.
  A value that is already `bool` needs no `CMP ne`.
- `MUL`, `DIV`, `MODULO` (`*` `/` `%`).
  Signed vs unsigned matters for `DIV`/`MODULO`, and float vs int matters too.
- `ADD`, `SUB`, `SHIFT_LEFT`, `SHIFT_RIGHT` (arithmetic vs logical shift, decided by type).
- `CMP` with a predicate: `eq ne lt le gt ge`, plus signed, unsigned or float.
  It must also accept pointers, and enums for `eq` and `ne`.
- `AND`, `XOR`, `OR` as **bitwise** ops only.
  `&&` and `||` must not lower to these (see [Calls and Expression-Level Control Flow](#calls-and-expression-level-control-flow)).
- `CAST` (from type → to type): one op for explicit `cast<T>(e)` and every implicit conversion that C semantics bring in (integer promotions, usual arithmetic conversions).
  It can be split later into trunc/ext/int↔float/ptr↔int.
  A cast to or from an enum treats the enum as a `u32`.

## Calls and Expression-Level Control Flow
| Op | Covers |
|---|---|
| `CALL` (direct, def) | `f(args)`, `c::f(args)`, `S::f(args)`; `x.f(args)` with the address of `x` as the first argument; `p->f(args)` with the value of `p` as the first argument |
| **`CALL_INDIRECT`** (callee value) | calling an expression of type `*func(...)` |
| `IF` **with results** + **`YIELD`** terminator | `a ? b : c`, `a && b`, `a \|\| b` |

`&&`, `||` and `?:` must short-circuit because operands can be calls, so a `SELECT` op is not enough to express them.

## Statements and Structured Control Flow
| Op | Covers |
|---|---|
| `IF` (cond; then-region, else-region; optional result type) | `if`/`else`, `else if` (nested `IF` inside the else-region) |
| `LOOP` with separate **cond**, **body** and **step** regions, plus a "test first / test last" flag | `while`, `do … while`, `for` |
| `IF` chain (no dedicated op) | `switch` |
| `BREAK` (innermost enclosing loop) | `break` |
| **`CONTINUE`** (innermost enclosing loop) | `continue` |
| `RETURN` (0 or 1 operand) | `return`, `return e` |
| **`YIELD`** | terminator for value-producing regions (the loop cond, `IF` with results) |

Non-obvious requirements:
- **Loops need a separate step region** because `continue` in a `for` must still run the step clause.
  A single `LOOP { body }` with an `IF … BREAK` at the top would skip the step.
- **`BREAK` and `CONTINUE` have no operands: both act on the innermost enclosing `LOOP`.**
  There is no labeled `break`, and `switch` is not a target, so the nesting alone determines the loop, even when the `break` sits inside several nested `IF`s.
  They can only appear in a loop's body region, because expressions and the `for` step clause cannot contain them.
- **`IF` produces a result through `YIELD`.**
  An `IF` whose result type is not `void` ends both regions with `YIELD v`, and `v` becomes the `IF`'s result.
  A statement-level `IF` has result type `void`, and its regions do not yield.
- **Both regions of an `IF` continue with the op that follows the `IF`.**
  This happens when a region reaches its end or its `YIELD`, and needs no explicit jump.
  A region that ends in `RETURN`, `BREAK` or `CONTINUE` does not continue there.
- **A `void` function that can reach the end of its body gets a `RETURN` without an operand there.**
  It covers the closing `}` of the body.
  A non-`void` function never reaches its end, which is checked when it is parsed, so it needs no such `RETURN`: its entry block can end with e.g. an `IF` whose regions both end in `RETURN`.
- **`switch` has no fallthrough, so it behaves like a nested `if`.**
  Each case runs only its own statements and then continues after the `switch`.
  `switch (x) { case 1: case 2: A default: B }` lowers to `IF (x == 1 || x == 2) { A } else { B }`; a `default` that is not last still becomes the final `else`.
  `switch` is therefore not a break target: `break` and `continue` inside a case act on the enclosing loop, as they would inside an `if`.

## Definition Level (not ops)
- `func`: a region whose entry block starts by reading each parameter with a `PARAM` (parameter index) op and storing it in its `ALLOCA`.
- `const`: a region that yields one value and is evaluated at compile time.
- `global`: a type only, with no initializer, matching the spec.
- `struct`, `enum` and `alias`: type-level, already in `Def.h`.

Several places need a **constant evaluator** over this IR (or over the AST): enum `= Expr`, `[T; Expr]`, the count in `[e; N]`, and `case` labels.

## Open Questions in syntax.md
These affect the op set:
1. **`float_lit` has no type.**
   `TypePrimitive` has no `f32`/`f64`, and neither does `TypeKind`, though the comment in `TypeImpl.h` mentions them.
   Either add float types (and float variants of the arithmetic, `CMP` and `CAST` ops) or drop `float_lit`.
2. **The type of `string_lit` is undefined.**
   It could be `*char`, `*u8` or `[char; N]`, and the answer decides what `CONST_STRING` returns.
3. **`let` scoping inside `switch` cases.**
   Without fallthrough, each case becomes its own `IF` region, so a `let` is scoped to its case.

## Changes to the Current `OpKind`
- Add: `CONTINUE`, `YIELD`, `CALL_INDIRECT`, `ELEM_PTR`, `PTR_DIFF`, `GLOBAL_ADDR`, `CONST_STRING`, `CONST_FLOAT`, `NEG`, `BIT_NOT`, aggregate construction ops.
- Change: `IF` gets results, `LOOP` gets cond and step regions and a test-first flag, `AND`/`OR` are explicitly bitwise.

## Extra Data
Some ops require data beyond a result type and operands:
- References to definitions (GLOBAL_ADDR, FUNC_ADDR, CALL)
- Type (CAST, SIZEOF, ALIGNOF)
- Indices (FIELD_PTR, EXTRACT_FIELD, ARRAY_SPLAT)
- Flags (CMP)