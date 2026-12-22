# DBLang Semantics
Defines what a valid program does when it runs, and how its data is laid out in memory.

The [syntax](syntax.md) defines which programs are valid and the type of every expression.
Everything here follows C (C23), so a DBLang program can be compiled like the equivalent C program.
Where C leaves a choice to the implementation, this document states the choice.

Two terms are used as in C:
- *Undefined behavior*: the program is wrong, and anything can happen.
  An implementation does not have to detect it, and can assume that it never happens.
- *Unspecified*: one of several outcomes happens. The implementation picks one, does not have to document which, and can pick a different one each time.

In a [constant expression](const.md), undefined behavior in an operation that is evaluated is an error at compile time.

## Arithmetic
The operands are first converted as described in [Types and Conversions](syntax.md#types-and-conversions), and the operation is performed in the resulting type.
Below, "the type" of an operation is that type.

### Integers
Signed integers use two's complement.

**Overflow.** The result of `+`, `-` (unary and binary) and `*` may not fit in the type:
- In an unsigned type, the result wraps: it is reduced modulo 2^N, where N is the width of the type.
- In a signed type, it is undefined behavior.

`bool`, `i8`, `i16`, `u8` and `u16` are promoted to `i32`, so arithmetic on them is signed arithmetic in `i32`.
Storing the result in a narrower type is a conversion, which keeps the lowest bits and is always defined (see [Casts](syntax.md#casts)).
The same applies to compound assignment, and to `e++` and `e--`, which behave like `e += 1` and `e -= 1`.

```
let a: u32 = 0;
a -= 1;                         // 4294967295
let b: i32 = 2147483647;
b += 1;                         // undefined behavior
let c: i8 = 127;
c += 1;                         // -128: 127 + 1 is 128 as an i32, which is converted to i8
let d: u16 = 65535;
let e = d * d;                  // undefined behavior: overflows i32
let f = cast<u32>(d) * d;       // 4294836225
```

**Division.** `a / b` is rounded towards zero, and `a % b` is the matching remainder: `(a / b) * b + a % b` equals `a`.
The remainder is therefore zero or has the sign of `a`: `-7 / 2` is -3 and `-7 % 2` is -1.
It is undefined behavior if:
- `b` is zero, or
- `a / b` does not fit in the type, which only happens when the lowest value of a signed type is divided by -1.
  This applies to both `/` and `%`.

**Shifts.** The type of a shift is the promoted type of the left operand, with width N.
It is undefined behavior if the right operand is negative, or greater than or equal to N.
A `u8` is promoted to `i32`, so it can be shifted by up to 31.
- `a << b` is `a` times 2^b.
  In an unsigned type the result wraps.
  In a signed type, it is undefined behavior if `a` is negative or the result does not fit.
- `a >> b` is `a` divided by 2^b, rounded down.
  For a negative `a` this is an arithmetic shift, which copies the sign bit: `-7 >> 1` is -4.
  (C leaves this to the implementation; all common compilers do the same.)

**Bitwise operators.** `&`, `^`, `|` and `~` act on the two's complement representation, and are defined for all values.

### Floats
`f32` and `f64` are the IEEE 754 binary32 and binary64 formats, as in C with Annex F.
Results are rounded to nearest, ties to even.

No float operation is undefined behavior: an overflow gives an infinity, `1.0 / 0.0` is infinity, and `0.0 / 0.0` is NaN.
NaN is not equal to anything, including itself: every comparison with a NaN is false, except `!=`, which is true.
Since NaN is not equal to zero, it is true as a condition.

### Conversions
[Casts](syntax.md#casts) defines the result of a conversion. The remaining cases are:
- **Float to integer** drops the fraction: `cast<i32>(-1.9)` is -1.
  It is undefined behavior if the result does not fit in the integer type, or if the value is infinite or NaN.
  In particular, `cast<u8>(300.0)` is undefined behavior, although `cast<u8>(300)` is 44.
  Conversion to `bool` is always defined, because it only compares to zero.
- **Integer to float**, and **`f64` to `f32`**, give the nearest value of the target type, or an infinity if the value is out of range.

These rules apply to implicit conversions as well.

## Evaluation Order
Statements are executed in order, and each one is finished before the next one starts.
Within an expression or simple statement, **the order in which operands are evaluated is unspecified**, as in C.
This includes:
- Both operands of a binary operator, and both parts of `e[i]`.
- The arguments of a call, including the implicit first argument of `x.f(args)` and `p->f(args)`, and the function pointer that is called.
- The fields of a struct literal and the elements of an array literal.
- Both sides of an assignment, including when the old value of `a` in `a op= b` is read.

Precedence and associativity only decide how operands are grouped, not when they are evaluated: in `f() + g() * h()`, the three functions can be called in any order.

The order is only guaranteed where it is needed:
- The operands of an operator are evaluated before the operator is applied.
- The arguments and the function pointer are evaluated before the function is called.
- The value of an initializer or assignment is computed before it is stored, and all elements of an array literal are evaluated before the first one is stored.
- `a && b` evaluates `a` first, and `b` only if `a` is true. `a || b` evaluates `b` only if `a` is false.
- `c ? a : b` evaluates `c` first, and then only one of `a` and `b`.

Function calls do not overlap: when one expression calls two functions, one returns before the body of the other starts.
Other parts of the expression can still be evaluated between the two calls.

Only function calls can modify memory while an expression is evaluated, because assignment, `++` and `--` are statements.
Unlike in C, where `i = i++ + 1` is undefined behavior, the order therefore only affects which of several values an expression has: it never causes undefined behavior by itself.
Use a `let` for each call whose order matters:

```
let sum = next() + next() * 10;    // unspecified which call is first
a[i] = advance(&i);                // unspecified whether a[i] uses the old or the new i

let first = next();                // always called first
let second = next();
let sum = first + second * 10;
```

## Data Layout
The size and alignment of a type are the results of `sizeof(T)` and `alignof(T)`, in bytes.
The address of a value is always a multiple of the alignment of its type, and the size of a type is always a multiple of its alignment.
Using a `*T` whose address is not a multiple of `alignof(T)` to read or write memory is undefined behavior.

The layout is the one that the C ABI of the target gives to the equivalent C type, so values can be shared with C code.

| Type | Equivalent C type | Size |
|---|---|---|
| `bool` | `bool` | 1 |
| `i8`, `u8` | `int8_t`, `uint8_t` | 1 |
| `i16`, `u16` | `int16_t`, `uint16_t` | 2 |
| `i32`, `u32` | `int32_t`, `uint32_t` | 4 |
| `i64`, `u64` | `int64_t`, `uint64_t` | 8 |
| `i128`, `u128` | `__int128`, `unsigned __int128` | 16 |
| `isize`, `usize` | `intptr_t`, `uintptr_t` | the size of a pointer |
| `f32`, `f64` | `float`, `double` | 4, 8 |
| an enum | `uint32_t` | 4 |
| a pointer, including function pointers | a pointer | the size of a pointer |

The alignment is that of the C type, which on most 64-bit targets is equal to the size.
On a target without `__int128`, the alignment of `i128` and `u128` is 16.

### Structs
Fields are never reordered. The layout is determined by going through the fields in declaration order:
1. The first field is at offset 0.
2. Every other field is at the lowest offset that is a multiple of its alignment and not before the end of the previous field.
3. The alignment of the struct is the largest alignment of its fields.
4. The size of the struct is the end of the last field, rounded up to a multiple of the alignment of the struct.

A field declared as `[T; N]` has the alignment of `T` and size `N * sizeof(T)`: there is no padding between the elements of an array, other than the padding inside each element.

```
def Example = struct {
    a: u8,             // offset 0, followed by 3 bytes of padding
    b: u32,            // offset 4
    c: [u16; 3],       // offset 8
    d: u8,             // offset 14, followed by 1 byte of padding
}                      // size 16, alignment 4
```

The value of padding bytes is unspecified, and copying a struct does not have to copy them.

**A struct without fields has size 0 and alignment 1.**
Standard C does not allow such a struct; this is what GCC and Clang do in C (in C++ the size is 1).
It takes no space as a field or array element, so different values can have the same address.
`p - q` is an error if the pointee type has size 0, because it would divide by zero; this includes structs that only have fields of size 0.
