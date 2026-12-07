# DBLang Syntax
Details the grammar of DBLang.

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
Example: to reference `MyDef` defined in source file `a/b/c.dblang`, write:

```
import "a/b/c"

def MyAlias = alias c::MyDef
```

## Definitions
A definition starts with the keyword `def`:

```
Def = "def" (ident "::")? ident "=" AnyDef;
AnyDef = StructDef | EnumDef | AliasDef | FuncDef | ConstDef | GlobalDef;
```

Most definitions use a single identifier, the only exception being member functions of struct or enum types.

A reference to a definition is a path of identifiers separated by `::`:

```
DefRef = ident ("::" ident)*;
```

The path can start with the name of an imported file, and can end with an enum value or member function of a type.
Which definition a path refers to is resolved after parsing.

### Struct
A struct is a user-defined type with named fields.

```
StructDef = "struct" "{" StructFields? "}";
StructFields = StructField ("," StructField)* ","?;
StructField = ident ":" Type;
```

### Enum
A named set of integer constants.

```
EnumDef = "enum" "{" EnumAlt ("," EnumAlt)* ","? "}";
EnumAlt = ident ("=" Expr)?;
```

### Alias
Make an existing definition available under a different name.

```
AliasDef = "alias" DefRef;
```

### Function
Functions follow a Rust-like syntax:

```
FuncDef = "func" "(" FuncParams? ")" ("->" Type)? Block; 
FuncParams = FuncParam ("," FuncParam)* ","?;
FuncParam = ident ":" Type;
```

Function defs whose name consists of two parts indicate a member function.
For example, a function `def MyStruct::my_func = func(..) { ... }` is a member of `MyStruct`, and can be called as `myStructInstance.my_func()`.

### Const
A compile-time constant value.

```
ConstDef = "const" ":" Type "{" Expr "}";
```

### Global
A global mutable variable.

```
GlobalDef = "global" ":" Type;
```

The value of a global variable before it is first assigned to is undefined.

### Type
```
Type = TypePrimitive | TypeDef | TypeArray | TypePointer | TypeFunction;
TypePrimitive = "void"
              | "bool" 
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
TypeArray = "[" Type ";" Expr "]";
TypePointer = "*" Type;
TypeFunction = "func" "(" FuncParams? ")" ("->" Type)?;
```

It is valid for an implementation to reject any array type where the size expression is not an integer literal.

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
SwitchCase = SwitchLabel+ Stmt*;
SwitchLabel = "case" Expr ":" | "default" ":";

WhileStmt = "while" "(" Expr ")" Block;
DoWhileStmt = "do" Block "while" "(" Expr ")" ";";
ForStmt = "for" "(" SimpleStmt? ";" Expr? ";" SimpleStmt? ")" Block;
```

Assignment, increment and decrement are statements, not expressions, so they cannot be chained or nested: `a = b = c;` and `a[i++] = 0;` are syntax errors.
The operand being modified must be an lvalue, which is checked after parsing.

Any expression can be used as a statement, e.g. a function call `foo();`.
There is no null statement: an empty body is written `{}`.

A `let` declaration introduces a local variable that is in scope until the end of the enclosing block.
The initializer is required; if the type is omitted, it is the type of the initializer.

The bodies of `if`, `else`, `switch`, `while`, `do` and `for` are always blocks, so there is no dangling `else`.
`else if` is allowed without braces around the nested `if`.

Labels only exist as `case` and `default` labels directly inside a `switch`, and there is no `goto`.
Unlike C, there is no fallthrough: a case runs only its own statements and then continues after the `switch`, so a `switch` behaves like a chain of `if`/`else if`.
A `switch` is not a target for `break` or `continue`: inside a case, both act on the enclosing loop.
Case expressions must be constant, which is checked after parsing.

A `let` in the first clause of a `for` is scoped to the loop.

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
     | "[" ArrayElems? "]"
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

Literal = int_lit | float_lit | char_lit | string_lit | "true" | "false";
CallArgs = Expr ("," Expr)*;

FieldInits = FieldInit ("," FieldInit)* ","?;
FieldInit = ident ":" Expr;
ArrayElems = Expr ("," Expr)* ","?;
```

A `DefRef` expression names one of:
- A local variable or function parameter, e.g. `x`.
- A function, constant or global in the same file, e.g. `my_func` or `MY_CONST`.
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
- An array literal lists its elements, `[1, 2, 3]`, or repeats one value a constant number of times, `[0; 16]`.
  The element type is inferred from the elements.

There is no ambiguity between a struct literal and a block, because the conditions of `if`, `switch`, `while` and `for` are parenthesized.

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
- The operands of `<<` and `>>` are promoted separately. The result has the promoted type of the left operand.
- Comparisons (`<`, `>`, `<=`, `>=`, `==`, `!=`) have type `bool`.
- The operands of `!`, `&&` and `||` must be scalar (arithmetic or pointer), and are compared to zero. The result has type `bool`.
  The same applies to the conditions of `if`, `while`, `do`, `for` and `?:`.
- Pointer arithmetic: `p + i`, `i + p` and `p - i`, with `p` a pointer and `i` an integer, have the type of `p`.
  `p - q`, with `p` and `q` of the same pointer type, has type `isize`.
  Pointers of the same type can be compared.
- `e[i]` requires `e` to be an array or a pointer and `i` an integer, and has the element (pointee) type.
- In `c ? a : b`, if `a` and `b` have arithmetic types, both are converted with the usual arithmetic conversions.
  Otherwise they must have the same type.

A value is implicitly converted to the type of the target in an assignment, an initializer with a type (`let x: T = e`), a function argument, a `return` value and a field initializer of a struct literal, if:
- both types are arithmetic types (converting to `bool` compares to zero), or
- one is `*void` and the other a pointer type.

Any other conversion requires `cast<T>(e)`.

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
if       import   isize    let      return   sizeof   struct   switch
true     u8       u16      u32      u64      u128     usize    void
while
```

Keywords are reserved: a sequence of characters that matches `ident` and is spelled the same as a keyword is that keyword, not an identifier.

### Identifier
```
ident = nondigit (nondigit | digit)*;
nondigit = "_" | "a".."z" | "A".."Z";
digit = "0".."9";
```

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