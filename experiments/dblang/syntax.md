# DBLang Syntax
Details the grammar of DBLang.
What a program does when it runs, and how data is laid out in memory, is defined in [Semantics](semantics.md).

The grammar has two levels:
- The *lexical grammar* splits source text into tokens.
  Its rules have `snake_case` names, and are defined in [Lexical Structure](#lexical-structure).
- The *syntactic grammar* builds definitions, statements and expressions from tokens.
  Its rules have `PascalCase` names.

## Source Files
A DBLang program is a collection of source files that are linked together.

```
SourceFile = Import* Def*;

Import = "import" ImportPath;
ImportPath = string_lit;
```

Import paths are file system paths with the `.dblang` extension stripped, relative to the project root.
The project root is a directory that is given to the compiler, by default the current working directory.
An import path consists of one or more [identifiers](#identifier) separated by a single `/`, so `"/a"`, `"../a"`, `"a//b"`, `"my-lib"` and `"a/struct"` (a keyword) are errors.

Example: to reference `MyDef` defined in source file `a/b/c.dblang`, write:

```
import "a/b/c"

def MyAlias = alias c::MyDef
```

The last component of the path is the name of the import, `c` in this example.
Definitions of an imported file can only be referred to through this name: `MyDef` by itself is not defined here.

It is an error if:
- Two imports have the same name, as in `import "a/c"` and `import "b/c"`.
- An import has the same name as a definition in the importing file, as in `import "a/c"` and `def c = struct {}`.
  A member function `S::c` does not conflict, since its name is not `c`.
- Files import each other, directly or through other files: if `a` imports `b`, then `b` cannot import `a`, nor any file that leads back to `a`.
  A file cannot import itself either.

Imports are not transitive: the imports of an imported file are not visible.
If `b` imports `c`, a file that imports `b` cannot use `b::c::T` or `c::T`; it has to import `c` itself.
The exception is an [alias](#alias) defined in the imported file, which is visible like any other definition, even if it names a type from a file that is not imported here:

```
// c.dblang
def T = struct { x: i32 }

// b.dblang
import "c"
def U = alias c::T
def make = func() -> c::T { ... }

// a.dblang
import "b"
def f = func() {
    let t: b::U = b::make();    // b::U is the same type as c::T
    let u: b::c::T = t;         // error: the imports of b are not visible
}
```

Only names are hidden, not types: `let t = b::make();` is also valid in `a.dblang`, and so is `t.x`.

## Definitions
A definition starts with the keyword `def`:

```
Def = "def" (ident "::")? ident "=" AnyDef;
AnyDef = StructDef | EnumDef | AliasDef | FuncDef | ConstDef | GlobalDef;
```

Most definitions use a single identifier, the only exception being member functions of struct or enum types.
A name `S::f` is only allowed for a function, and `S` must be a struct or enum defined in the same file, see [Function](#function).
`def S::x = const: i32 { 1 }` is an error, and so is `def f::g = func() {}` if `f` is a function, or if there is no definition `f`.

It is an error if two definitions in one file have the same name.
`S::f` is a different name from `f` and from `S`, so a member function can have the same name as a definition that is not a member.

A reference to a definition is a path of identifiers separated by `::`:

```
DefRef = ident ("::" ident)*;
```

The path can start with the name of an imported file, and can end with an enum value or member function of a type.

### Order of Definitions
The *declaration* of a definition is the part that does not contain expressions:
- the field types of a struct,
- the type named by an alias,
- the parameter and return types of a function,
- the type of a constant,
- the type of a global.

A definition that is named in a declaration must be defined earlier in the file, or in an imported file.
The only exception is that the fields of a struct can refer to the struct itself, see [Struct](#struct).

All other names can refer to any definition in the file, before or after the use.
These are the names in expressions: function bodies, the values of constants, explicit enum values, `case` labels, and the sizes and counts of arrays.
The name of a member function `S::f` can also come before or after the definition of `S`, but its parameter and return types are a declaration, so they follow the rule above.

This allows all declarations to be read in a single pass, in order, after which the expressions can be read with every definition already known.

```
def Node = struct { value: i32, next: *Node }       // refers to itself through a pointer
def List = struct { head: *Node }                   // Node is defined above
def Buf = struct { data: [u8; SIZE] }               // an array size is an expression: SIZE can come later

def len = func(l: *List) -> usize {
    return count(l->head);                          // count is defined below
}
def count = func(n: *Node) -> usize { ... }
def SIZE = const: usize { LIMIT * 2 }               // LIMIT is defined below
def LIMIT = const: usize { 8 }

def Pair = struct { a: *Other }                     // error: Other is not defined yet
def Other = struct { p: *Pair }
```

A consequence is that two different structs cannot both have a pointer to the other.
Use a `*void` field in the first one, and cast it to the right pointer type where it is used.

It is an error if the value of a constant or an explicit enum value depends on itself, directly or through other constants and enum values, as in `def A = const: i32 { B }` and `def B = const: i32 { A + 1 }`.

### Struct
A struct is a user-defined type with named fields.

```
StructDef = "struct" "{" StructFields? "}";
StructFields = StructField ("," StructField)* ","?;
StructField = ident ":" StorageType;
```

A field can be an array, see [Storage Type](#storage-type).

A field can only have a type that is defined before the struct (see [Order of Definitions](#order-of-definitions)), or refer to the struct itself through a pointer.
A struct cannot contain itself by value, since it would have an infinite size: `def S = struct { s: S }` and `def S = struct { s: [S; 2] }` are errors, but `def S = struct { s: *S }` is valid.
The signature of a function pointer can use the struct in any way, also by value, as in `def S = struct { f: *func(s: S) -> S }`, since the field itself is only a pointer.

### Enum
A distinct type with a named set of constants, represented as a `u32`.

```
EnumDef = "enum" "{" EnumAlt ("," EnumAlt)* ","? "}";
EnumAlt = ident ("=" Expr)?;
```

An enum has the size and alignment of `u32`, but it is not an integer type: `MyEnum::CASE` has type `MyEnum`, so `MyEnum::CASE == 5` is an error.
See [Types and Conversions](#types-and-conversions) for the operations that enums support.

An explicit value must be a [constant expression](const.md) of integer type whose value fits in a `u32`, which is checked after parsing.
Without an explicit value, the first alternative is 0, and every other alternative is one more than the alternative before it.
It is an error if that does not fit in a `u32`.
As in C, multiple alternatives can have the same value.

### Alias
Make an existing type available under a different name.

```
AliasDef = "alias" Type;
```

Any [type](#type) can be aliased: a primitive type, a pointer type (including a function pointer), a struct, an enum or another alias.
As in any `Type`, a `DefRef` must name a type, so an alias of a function, constant, global or enum value is an error: `def g = alias f` is not allowed if `f` is a function.
The type must be defined before the alias (see [Order of Definitions](#order-of-definitions)), so aliases cannot form a cycle, and `def L = alias *L` is an error; use a struct for a recursive type.

An alias is the same type as the one it names, not a new type, and can be used wherever a type can.
An alias of a struct or enum can also be used wherever the name of that struct or enum can:
as the name of a struct literal, and as the first part of a path, so given `def P = alias Point`, `P::f` is the member function `Point::f`, and given `def E = alias MyEnum`, `E::CASE` is `MyEnum::CASE`.
The only exception is the definition of a member function, see [Function](#function).

```
def Size = alias u64
def Callback = alias *func(x: i32) -> bool
def P = alias Point
def E = alias MyEnum

let n: Size = 4;                // a u64

let p: P = P { x: 1, y: 2 };    // a Point
P::move_x(&p, 1);               // Point::move_x
let e: MyEnum = E::CASE;        // the same type, so no conversion
```

### Function
Functions follow a Rust-like syntax:

```
FuncDef = "func" "(" FuncParams? ")" ("->" ReturnType)? Block;
FuncParams = FuncParam ("," FuncParam)* ","?;
FuncParam = ident ":" Type;
ReturnType = Type | "void";
```

Parameters behave like `let` bindings at the start of the function body, initialized with the arguments of the call.
They can be assigned to and have their address taken; assigning to a parameter does not affect the caller.

Function defs whose name consists of two parts indicate a member function.
For example, a function `def MyStruct::my_func = func(..) { ... }` is a member of `MyStruct`, and can be called as `myStructInstance.my_func()`.
It is an error to define a member function with the same name as a field of the struct, so `x.f` always refers to either a field or a member function.
Likewise, a member function of an enum cannot have the same name as one of its alternatives, so `MyEnum::f` is never ambiguous.

Member functions must be defined under the name of the type itself, not under an [alias](#alias): given `def P = alias Point`, `def P::f = func(..) { ... }` is an error.

A member function `f` of a type `S` can be called in three ways:
- `S::f(args)` is a regular call, without an implicit argument.
- `x.f(args)`, where `x` has type `S`, means `S::f(&x, args)`.
  As for any use of `&`, `x` must be an [lvalue](#lvalues), so `make_point().f()` is an error.
- `p->f(args)`, where `p` has type `*S`, means `S::f(p, args)`.

The implicit argument is checked like any other argument, so `x.f()` and `p->f()` require that the first parameter of `f` accepts a `*S`.

```
def Point::move_x = func(p: *Point, dx: i32) { p->x += dx; }

point.move_x(1);       // Point::move_x(&point, 1)
(&point)->move_x(1);   // the same
```

### Const
A compile-time constant value.

```
ConstDef = "const" ":" Type "{" Expr "}";
```

The value must be a [constant expression](const.md), which is checked after parsing.
It is implicitly converted to the type of the constant, like the initializer of a `let` with a type (see [Types and Conversions](#types-and-conversions)), so `const: u8 { 1 }` is a `u8`.

### Global
A global mutable variable.

```
GlobalDef = "global" ":" StorageType;
```

A global can be an array, see [Storage Type](#storage-type).

The value of a global variable, or of an element of a global array, is undefined before it is first assigned to.

### Type
```
Type = TypePrimitive | TypeDef | TypePointer;
TypePrimitive = "bool"
              | "i8" 
              | "i16"
              | "i32"
              | "i64"
              | "i128"
              | "isize"
              | "u8" 
              | "u16"
              | "u32"
              | "u64"
              | "u128"
              | "usize"
              | "f32"
              | "f64";
TypeDef = DefRef;
TypePointer = "*" (Type | TypeFunction | "void");
TypeFunction = "func" "(" FuncParams? ")" ("->" ReturnType)?;
```

A function type can only appear behind a pointer, because functions are not values: `*func(a: i32) -> bool` is a type, `func(a: i32) -> bool` is not.

`void` is not the type of any value, so it can only be a return type or appear behind a pointer.
For example, `let x: void = e`, `cast<void>(e)` and `sizeof(void)` are errors.
Omitting the return type of a function is the same as writing `-> void`.
A call of a function that returns `void` can only be used as a statement.

### Storage Type
Struct fields and globals can be declared as a fixed-size array:

```
StorageType = Type | StorageArray;
StorageArray = "[" Type ";" Expr "]";
```

`[T; N]` reserves space for `N` consecutive elements of type `T`.
It is not a `Type`, so it cannot be the type of a local variable, function parameter, return value or constant, the target of a pointer or cast, or the operand of `sizeof` or `alignof`.
The elements cannot be arrays either: `[[i32; 4]; 4]` is a syntax error.
Use `[i32; 16]`, or an array of structs that have an array field.
See [Arrays](#arrays) for how arrays are used.

The size `N` must be a [constant expression](const.md) of integer type, which is checked after parsing.
Its value must be at least 1: as in C, there are no arrays without elements, so `[T; 0]` is an error.
It is valid for an implementation to reject any size that is not an integer literal.
The same applies to the count `N` in an array literal `[e; N]`.

### Block
A block is a collection of statements.

```
Block = "{" Stmt* "}";
```

## Statement
Statements follow C (C23 §6.8), with the differences listed below.

```
Stmt = SimpleStmt ";"
     | Block
     | IfStmt
     | SwitchStmt
     | WhileStmt
     | DoWhileStmt
     | ForStmt
     | "return" Expr? ";"
     | "break" ";"
     | "continue" ";";

SimpleStmt = LetDecl
           | Expr
           | Expr AssignOp Expr
           | Expr ("++" | "--");
AssignOp = "=" | "*=" | "/=" | "%=" | "+=" | "-=" | "<<=" | ">>=" | "&=" | "^=" | "|=";
LetDecl = "let" ident (":" Type)? "=" Expr;

IfStmt = "if" "(" Expr ")" Block ("else" (IfStmt | Block))?;

SwitchStmt = "switch" "(" Expr ")" "{" SwitchCase* "}";
SwitchCase = SwitchLabel+ Block;
SwitchLabel = "case" Expr ":" | "default" ":";

WhileStmt = "while" "(" Expr ")" Block;
DoWhileStmt = "do" Block "while" "(" Expr ")" ";";
ForStmt = "for" "(" SimpleStmt? ";" Expr? ";" SimpleStmt? ")" Block;
```

Assignment, increment and decrement are statements, not expressions, so they cannot be chained or nested: `a = b = c;` and `a[i++] = 0;` are syntax errors.
The operand being modified must be an [lvalue](#lvalues).

A compound assignment `a op= b` means `a = a op b`, except that `a` is evaluated only once.
The operands are converted as for the binary operator, and the result is implicitly converted back to the type of `a`: if `a` is a `u8`, `a += 1` adds two `i32`s and converts the sum to `u8`.
It is an error if `a op b` or the conversion is not allowed, so with pointers `p` and `q`, `p += 1` is valid but `p -= q` is not.

The operand of `++` and `--` must have an integer type or a pointer type that supports pointer arithmetic; `bool`, `f32`, `f64` and enums are errors.
`e++` adds 1 to an integer, or moves a pointer to the next element, like `p + 1`; `e--` does the opposite.
The type of the operand does not change, and `e` is evaluated only once.

`break` and `continue` act on the innermost `while`, `do` or `for` loop whose body contains them, as in C.
It is an error to use them anywhere else, e.g. directly in a function body or in a `switch` that is not inside a loop.

Any expression can be used as a statement, e.g. a function call `foo();`.
There is no null statement: an empty body is written `{}`.

A `let` declaration introduces a local variable that is in scope until the end of the enclosing block.
The initializer is required; if the type is omitted, it is the type of the initializer.
See [Local Names](#local-names) for what happens if the name is already in use.

The bodies of `if`, `else`, `while`, `do` and `for`, and of each `switch` case, are always blocks, so there is no dangling `else`.
`else if` is allowed without braces around the nested `if`.

Labels only exist as `case` and `default` labels directly inside a `switch`, and there is no `goto`.
Each case is one or more labels followed by a block, so a `let` in a case is in scope only until the end of that case.
Unlike C, there is no fallthrough: a case runs only its own block and then continues after the `switch`, so a `switch` behaves like a chain of `if`/`else if`.
A `switch` is not a target for `break` or `continue`: inside a case, both act on the enclosing loop.
Case expressions must be [constant](const.md), which is checked after parsing.

The expression after `switch` must have an integer type or an enum type, and is evaluated exactly once.
`bool`, floats, pointers and structs cannot be switched on; use `if` instead.
It is not promoted: `switch` on a `u8` compares `u8` values.
- In a `switch` on an integer type, every `case` expression must have an integer type, and its value is converted to the type of the `switch` expression.
  It is an error if the value cannot be represented in that type, so `case 300:` is an error in a `switch` on a `u8`, and `case -1:` in a `switch` on a `u32`.
- In a `switch` on an enum, every `case` expression must have that same enum type.

It is an error if two `case` labels in one `switch` have the same value after this conversion, even in the same case, and if a `switch` has more than one `default`.
Enum alternatives that have the same value count as the same `case` value.
A `switch` does not need a `default` or a `case` for every value, and when no label matches, no case runs.

```
switch (x) {
    case 1: case 2: {
        let y = x * 2;
        g(y);
    }
    default: {
        g(0);             // y is not in scope here
    }
}
```

A `let` in the first clause of a `for` is scoped to the loop.

### Returning
In a function with a return type other than `void`, every `return` must have a value, which is converted to the return type (see [Types and Conversions](#types-and-conversions)).
In a function without a return type, or with return type `void`, a `return` cannot have a value, not even an expression of type `void`.
Such a function also returns when it reaches the end of its body.

It is an error if a non-`void` function can reach the end of its body.
This is decided from the structure of the body alone: the body must be a block that *always returns*.
The statements that always return are:
- A `return`.
- A block that contains a statement that always returns.
- An `if` with an `else`, where both branches always return.
- A `switch` with a `default`, where all cases always return.
  The `default` is required even if the cases cover all alternatives of an enum, because an enum can have other values.
- An infinite loop without a `break` that acts on it: a `while` or `do` whose condition is the literal `true`, or a `for` without a condition or with the literal `true`.

No other statement always returns, and conditions are not evaluated:

```
def sign = func(x: i32) -> i32 {
    if (x < 0) { return -1; }
    if (x >= 0) { return 1; }
}                                // error: can reach the end of the body
```

### Local Names
A local variable or function parameter can have the same name as an outer local or a top-level definition, which it then *shadows*: the name refers to the innermost local that is in scope.
A name can also be declared again in the same scope, possibly with a different type.
This introduces a new variable that shadows the previous one until the end of the block; the previous variable is not modified, and pointers to it remain valid.
Function parameters are in the same scope as the function body, so a `let` can redeclare them, but two parameters of one function cannot have the same name.

A variable is in scope only after its own declaration, so its initializer can still use the variable that it shadows:

```
def f = func(x: i32) {
    let x = x + 1;        // the parameter x, plus 1
    let x = cast<f64>(x); // a new variable with a different type
    {
        let x = true;     // shadows the f64 until the end of this block
    }
    g(x);                 // the f64
}
```

Only a `DefRef` expression that is a single identifier can refer to a local.
Types, the name of a struct literal and paths such as `MyEnum::CASE` always refer to definitions, even if a local has the same name.

## Expression
Expressions follow the syntax of C (C23 §6.5), with these differences:
- There are no comma, assignment, increment or decrement operators.
- `sizeof` only takes a type.
- Casts are written `cast<T>(e)`.
- Struct instances are created with `S { x: e1, y: e2 }` instead of compound literals.

```
Expr = DefRef
     | Literal
     | "(" Expr ")"
     | DefRef "{" FieldInits? "}"
     | "[" ArrayElems "]"
     | "[" Expr ";" Expr "]"
     | "cast" "<" Type ">" "(" Expr ")"
     | "sizeof" "(" Type ")"
     | "alignof" "(" Type ")"
     | Expr "[" Expr "]"                          [assoc=left, prec=13]
     | Expr "(" CallArgs? ")"                     [assoc=left, prec=13]
     | Expr ("." | "->") ident                    [assoc=left, prec=13]
     | ("&" | "*" | "+" | "-" | "~" | "!") Expr   [assoc=right, prec=12]
     | Expr ("*" | "/" | "%") Expr                [assoc=left, prec=11]
     | Expr ("+" | "-") Expr                      [assoc=left, prec=10]
     | Expr ("<<" | ">>") Expr                    [assoc=left, prec=9]
     | Expr ("<" | ">" | "<=" | ">=") Expr        [assoc=left, prec=8]
     | Expr ("==" | "!=") Expr                    [assoc=left, prec=7]
     | Expr "&" Expr                              [assoc=left, prec=6]
     | Expr "^" Expr                              [assoc=left, prec=5]
     | Expr "|" Expr                              [assoc=left, prec=4]
     | Expr "&&" Expr                             [assoc=left, prec=3]
     | Expr "||" Expr                             [assoc=left, prec=2]
     | Expr "?" Expr ":" Expr                     [assoc=right, prec=1];

Literal = int_lit | float_lit | char_lit | string_lit | "true" | "false" | "null";
CallArgs = Expr ("," Expr)*;

FieldInits = FieldInit ("," FieldInit)* ","?;
FieldInit = ident ":" Expr;
ArrayElems = Expr ("," Expr)* ","?;
```

A `DefRef` expression names one of:
- A local variable or function parameter, e.g. `x`.
- A function, constant or global in the same file, e.g. `my_func` or `MY_CONST`, unless a local [shadows](#local-names) it.
- A definition from an imported file, e.g. `c::my_func`.
- An enum value, e.g. `MyEnum::MY_ALT`, or `c::MyEnum::MY_ALT` if the enum is defined in an imported file.
- A member function, e.g. `MyStruct::my_func` or `c::MyStruct::my_func`.

In a struct literal, the `DefRef` names the struct type, e.g. `c::Point { x: 1, y: 2 }`.

Precedence and associativity:
- A higher `prec` binds tighter. Alternatives without a `prec` are atoms and bind tightest of all.
- An operand of an operator cannot be an unparenthesized expression with a lower `prec`.
  This only restricts operands that are not already enclosed by the operator's own tokens: the operands inside `[ ]`, `( )` and between `?` and `:` can be any expression.
- When an operand has the same `prec` as its operator, `assoc` decides the grouping: `a - b - c` is `(a - b) - c` and `a ? b : c ? d : e` is `a ? b : (c ? d : e)`.

Unlike C, there is no `_Generic`, and `alignof` uses the C23 spelling.

Compound literals use Rust syntax instead of C's `(T){ ... }`:
- A struct literal names the struct type followed by its fields: `Point { x: 1, y: 2 }`.
  Every field must be given exactly once, in the order in which the struct declares them.
  A missing, repeated, unknown or out-of-order field is an error, so `S {}` is only valid if `S` has no fields.
- An array literal lists its elements, `[1, 2, 3]`, or repeats one value a constant number of times, `[0; 16]`.
  It evaluates to a pointer to the first element, see [Arrays](#arrays).

There is no ambiguity between a struct literal and a block, because the conditions of `if`, `switch`, `while` and `for` are parenthesized.

### Lvalues
An *lvalue* is an expression that refers to a location in memory.
The lvalues are:
- A `DefRef` that names a local variable, function parameter or global, unless the global is an array.
- `*p`, where `p` is a pointer to a type other than a function or `void`.
  Dereferencing a `*void` is an error; cast it to another pointer type first.
- `e.f`, where `e` is an lvalue, and `p->f`, unless the field `f` is an array.
- `e[i]`, where `e` is a pointer that supports pointer arithmetic. `e` itself does not have to be an lvalue.
- `(e)`, where `e` is an lvalue.

All other expressions are not lvalues, e.g. literals, constants, enum values and the results of calls and casts.

Only an lvalue can be assigned to, or be the operand of `++` and `--`.
The operand of unary `&` must be an lvalue or name a function (see [Function Pointers](#function-pointers)), so `&1` and `&(a + b)` are errors.
If `e` is an lvalue of type `T`, `&e` has type `*T`.

### Arrays
An array is a fixed number of consecutive elements in memory.
Arrays only exist as storage: a struct field or global can be [declared as an array](#storage-type), and an array literal creates one, but no expression has an array type.
Elements are always accessed through a pointer.

**Indexing.** `e[i]` means `*(e + i)`, except that `e` must be the pointer and `i` the integer, so `5[p]` is an error.
The index is not checked against the number of elements.

**Array fields and globals.** If `g` is a global declared as `[T; N]`, the expression `g` has type `*T` and points to the first element.
The same applies to `e.f` and `p->f` if `f` is a field declared as `[T; N]`.
These expressions are not [lvalues](#lvalues), so an array cannot be assigned to as a whole, and `&g` and `&e.f` are errors.
Assigning, passing or returning a struct copies its array fields.

In `e.f`, `e` does not have to be an lvalue.
If it is not, the pointer refers to:
- For a constant, static memory that must not be modified.
- For any other expression, e.g. the call in `make_page().buf`, a temporary copy of the struct that exists until the end of the enclosing block.

**Array literals.** An array literal `[a, b, c]` stores its elements in a new array and has type `*T`, where `T` is the type of the elements.
It points to the first element.
All elements must have the same type: they are not converted to a common type, so `[1, 2.0]` is an error.
There must be at least one element, so `[]` is a syntax error.
`[e; N]` creates an array of `N` elements that all have the value of `e`, which is evaluated only once.
It has type `*T`, where `T` is the type of `e`.

The array exists until the end of the enclosing block, so `return [1, 2, 3];` returns a pointer that must not be used.
If the same literal is evaluated again before that, e.g. in the condition of a loop, it reuses the same memory.
All elements are evaluated before the first one is stored.
Where a [constant expression](const.md) is required, e.g. in the value of a constant, the array is instead placed in static memory that must not be modified.

```
let p = [1, 2, 3];               // *i32, points to 3 elements
let buf = [cast<u8>(0); 256];    // *u8, points to 256 elements
let rows = [[1, 2], [3, 4]];     // **i32, points to 2 pointers to 2 elements each
p = [4, 5, 6];                   // p points to another array, nothing is copied
```

**Initializing an array field.** The initializer of a field declared as `[T; N]` in a struct literal must be an array literal, optionally in parentheses.
In this position the literal does not create a separate array or have a type of its own: its elements are stored directly in the field.
It must have exactly `N` elements, and each of them is implicitly converted to `T` (see [Types and Conversions](#types-and-conversions)).
They do not need to have the same type.

```
def Page = struct { id: u32, buf: [u8; 4096] }

let page = Page { id: 1, buf: [0; 4096] };
page.buf[5] = 42;
let b = page.buf;      // *u8, points into page
let copy = page;       // copies the struct, including all elements of buf
page.buf = b;          // error: page.buf is not an lvalue
```

### Function Pointers
A function is not a value, so an expression that names a function can only be called, `f(x)`, or have its address taken with `&`.
`&f` is a pointer to the function `f`, e.g. of type `*func(a: i32) -> bool`:

```
let p: *func(a: i32) -> bool = &f;
let b = p(1);
```

A function pointer is called directly, `p(x)`.
It cannot be dereferenced or indexed, and does not support pointer arithmetic.

### Null
`null` is the null pointer: a pointer that does not point to any object.
It has type `*void`, so it converts implicitly to any pointer type: `let p: *i32 = null;`.
Without a type, `let p = null;` declares a `*void`.

### Types and Conversions
The type of every expression follows from the types of its operands, as in C (C23 §6.3).
The types of literals are given in [Lexical Structure](#lexical-structure).

The *arithmetic types* are `bool`, the integer types and `f32`/`f64`.

*Integer promotion* converts an operand of type `bool`, `i8`, `i16`, `u8` or `u16` to `i32`.
It applies to the operands of the unary `+`, `-` and `~`, and to the operands of the binary operators below.

The *usual arithmetic conversions* bring both operands of `*`, `/`, `%`, `+`, `-`, `<`, `>`, `<=`, `>=`, `==`, `!=`, `&`, `^` and `|` to a common type, which is also the type of an arithmetic result:
1. If either operand is `f64`, the other is converted to `f64`. Otherwise, if either is `f32`, the other is converted to `f32`.
2. Otherwise both operands are promoted. If they then have the same type, that is the common type.
3. Otherwise, if both are signed or both are unsigned, the narrower one is converted to the wider type.
4. Otherwise, if the unsigned type is at least as wide as the signed type, the signed operand is converted to the unsigned type.
5. Otherwise, the unsigned operand is converted to the signed type (which can represent all of its values).

`isize` and `usize` have the width of a pointer on the target.

Operators with other rules:
- The operands of `%`, `&`, `^`, `|`, `~`, `<<` and `>>` must have an integer type or `bool`, which promotion turns into an integer type.
  A float operand is an error, as in C, even if the other operand is an integer: `1.0 & 2` and `5.0 % 2` are errors.
- The operands of `<<` and `>>` are promoted separately. The result has the promoted type of the left operand.
- Comparisons (`<`, `>`, `<=`, `>=`, `==`, `!=`) have type `bool`.
- The operands of `!`, `&&` and `||` must be scalar (arithmetic or pointer), and are compared to zero. The result has type `bool`.
  The same applies to the conditions of `if`, `while`, `do`, `for` and `?:`.
- Pointer arithmetic: `p + i`, `i + p` and `p - i`, with `p` a pointer and `i` an integer, have the type of `p`.
  `p - q`, with `p` and `q` of the same pointer type, has type `isize`.
  `p - q` is an error if the pointee type has size 0 (see [Structs](semantics.md#structs)).
  None of these are allowed on a `*void`, because `void` has no size; cast it to another pointer type first.
  For the same reason, a `*void` cannot be indexed.
  Pointers of the same type can be compared.
  In `p == null` and `p != null` (or with the operands swapped), `null` is first converted to the type of `p`.
- Enum values can only be compared with `==` and `!=`, and only to a value of the same enum type.
  An enum is neither arithmetic nor scalar, so it cannot be an operand of any other operator above, or be used as a condition.
- Structs cannot be compared, not even with `==` and `!=`, and cannot be an operand of any other operator above or be used as a condition.
- `sizeof(T)` and `alignof(T)` are [constant expressions](const.md) of type `usize`, and give the size and alignment of `T` in bytes (see [Data Layout](semantics.md#data-layout)).
- `e[i]` requires `e` to be a pointer that supports pointer arithmetic and `i` an integer, and has the pointee type.
- In `c ? a : b`, if `a` and `b` have arithmetic types, both are converted with the usual arithmetic conversions.
  If one is the literal `null` and the other has a pointer type, `null` is converted to that type.
  Otherwise they must have the same type.

A value is implicitly converted to the type of the target in an assignment, an initializer with a type (`let x: T = e`), the value of a constant, a function argument, a `return` value, a field initializer of a struct literal and an element of an array literal that initializes an array field, if:
- both types are arithmetic types (converting to `bool` compares to zero), or
- one is `*void` and the other a pointer type.

Any other conversion requires `cast<T>(e)`.

### Casts
`cast<T>(e)` converts `e` to `T`, and is allowed only if:
- `e` already has type `T`, which does nothing,
- both types are arithmetic types,
- both types are pointer types, including function pointers and `*void`,
- one type is a pointer type and the other an integer type, or
- one type is an enum and the other an integer type.

Every other cast is an error, in particular between a struct and any other type, between two different enums, between an enum and `bool` or a float type, and between a pointer and `bool` or a float type.
Write `p != null` to get a `bool` from a pointer, and go through an integer type for the others, e.g. `cast<f64>(cast<u32>(MyEnum::CASE))`.

The value of the result:
- **Between arithmetic types**, the conversion is the same as the implicit conversion between them, and follows C (C23 §6.3.1), except that converting an integer to a narrower integer type, or to one of the same width but other signedness, keeps its lowest bits in two's complement: `cast<u8>(300)` is 44 and `cast<i8>(255)` is -1.
  Converting to `bool` compares to zero.
- **Between pointer types**, the address does not change, and `null` stays `null`.
- **From a pointer to an integer type**, the address is converted to `usize`, and that is converted to the target type like an integer.
  `null` becomes 0.
- **From an integer to a pointer type**, the value is converted to `usize` like an integer, and the result is that address.
  0 becomes `null`.
- **To or from an enum**, the cast behaves like a cast to or from `u32`: `cast<u32>(MyEnum::CASE)`, `cast<MyEnum>(5)`.
  Casting to an enum does not check that the value belongs to one of its alternatives.

## Lexical Structure
Source files are UTF-8.
Non-ASCII characters may only appear in comments and string literals.

### Tokens
The tokens are the keywords and punctuators that appear quoted in the syntactic grammar, plus `ident`, `int_lit`, `float_lit`, `char_lit` and `string_lit`.
The other lexical rules only help to define these.

Source text is split into tokens from left to right.
The next token is always the longest sequence of characters that can form a token, so `a<<=b` is `a`, `<<=`, `b`.

Whitespace (space, tab, carriage return and newline) and comments separate tokens and are otherwise ignored.

```
comment = "//" <any character except newline>*
        | "/*" <any sequence of characters not containing "*/"> "*/";
```

Block comments do not nest.

A numeric literal must not be directly followed by a digit, letter or `_`: `123abc`, `0x1g` are errors, not multiple tokens.

### Keywords
```
alias    alignof  bool     break    case     cast     const    continue
def      default  do       else     enum     f32      f64      false
for      func     global   i8       i16      i32      i64      i128
if       import   isize    let      null     return   sizeof   struct
switch   true     u8       u16      u32      u64      u128     usize
void     while
```

Keywords are reserved: a sequence of characters that matches `ident` and is spelled the same as a keyword is that keyword, not an identifier.

### Identifier
```
ident = nondigit (nondigit | digit)*;
nondigit = "_" | "a".."z" | "A".."Z";
digit = "0".."9";
```

An identifier consists of at most 254 characters. A longer one is an error.

### Integer Literal
```
int_lit = decimal_lit | hex_lit | binary_lit;
decimal_lit = "0" | nonzero_digit ("_"? digit)*;
hex_lit = ("0x" | "0X") hex_digit_seq;
binary_lit = ("0b" | "0B") binary_digit ("_"? binary_digit)*;

digit_seq = digit ("_"? digit)*;
hex_digit_seq = hex_digit ("_"? hex_digit)*;
nonzero_digit = "1".."9";
hex_digit = digit | "a".."f" | "A".."F";
binary_digit = "0" | "1";
```

The character `_` can be used as a digit separator: `1_000_000`, `0xFFFF_0000`.

Unlike C:
- There are no octal literals. A decimal literal other than `0` cannot start with `0`, so `0755` is an error rather than 493.
- There are no suffixes (`u`, `l`, `ll`, `wb`). Use e.g. `cast<usize>(42)` to force a particular type.
- The type of an integer literal is the first of `i32`, `i64` and `u64` that can represent its value, for decimal, hexadecimal and binary literals alike.
  A literal whose value does not fit in `u64` is an error.

An integer literal is never negative: `-1` is unary `-` applied to `1`.

### Floating-Point Literal
```
float_lit = digit_seq "." digit_seq? exponent?
          | "." digit_seq exponent?
          | digit_seq exponent;

exponent = ("e" | "E") ("+" | "-")? digit_seq;
```

Examples: `3.14`, `1.`, `.5`, `1e9`, `6.022e+23`.

A floating-point literal has type `f64`.

### Character Literal
```
char_lit = "'" c_char "'";
c_char = <any ASCII character except ', \ or newline> | escape_seq;

escape_seq = "\" simple_escape
           | "\x" hex_digit+;
simple_escape = "'" | '"' | "?" | "\" | "a" | "b" | "f" | "n" | "r" | "t" | "v";
```

The value of a character literal is the ASCII code of its character, or the value of its escape sequence.
Unlike C, a character literal has type `u8`, not `i32`.
The value of a hexadecimal escape sequence must fit in a `u8`, which is checked after lexing: `'\x41'` and `'\x00'` are valid, `'\x141'` is not.

### String Literal
```
string_lit = '"' s_char* '"';
s_char = <any character except ", \ or newline> | escape_seq;
```

The contents of a string literal are a sequence of bytes: an escape sequence contributes one byte, and any other character contributes its UTF-8 encoding.
As in C, a zero byte is appended to the contents.
A string literal has type `*u8`: the address of its bytes, which are stored in static memory and must not be modified.