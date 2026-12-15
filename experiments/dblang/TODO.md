# TODO
Open issues to resolve before and while implementing `parse_def`.
Suggestions are proposals, not decisions.

## Spec: needed for `parse_def`
1. **Scope of a `switch` case.**
   A `let` is in scope until the end of the enclosing block, but the statements of a case are not a `Block`, so `syntax.md` makes it visible in later cases.
   `ops.md` says that it is scoped to its case.
   The lifetime of array literals, "until the end of the enclosing block", has the same problem.
   - Suggestion: the statements of each case form their own block.
2. **Constant expressions are not defined.**
   `const` values, enum values, `case` labels and array sizes all need them.
   - Which expressions are constant? In particular: calls, `&f`, `&global`, string literals, array literals and references to other constants.
   - Suggestion: no calls. Enum values, `case` labels and array sizes must also have a value that is known at compile time, which excludes addresses.
3. **Implicit conversion of `const` values.**
   The value of a `const` is not in the list of places where implicit conversion happens, so `const: u8 { 1 }` is an error as written.
   - Suggestion: convert it like the initializer of a `let` with a type.
4. **Allowed explicit casts.**
   Only casts between enums and integers are fully specified.
   - What about pointer ↔ integer, enum ↔ `bool`/float, and structs?
   - Suggestion: allow arithmetic ↔ arithmetic, pointer ↔ pointer, pointer ↔ integer and enum ↔ integer, and nothing else.
5. **Float operands of integer operators.**
   Nothing rules out floats for `%`, `&`, `^`, `|`, `~`, `<<` and `>>`, and the usual arithmetic conversions seem to allow `1.0 & 2`.
   - Suggestion: an error for all of them.
6. **`switch` rules.**
   - Which types can be switched on? Suggestion: integers and enums.
   - How are the `case` values of an integer `switch` converted?
   - Are duplicate `case` values and multiple `default`s errors? Suggestion: yes, both.
7. **What an alias can refer to.**
   `syntax.md` allows any definition, but `parse_alias` and `AliasDef` only support types.
   - Suggestion: only types. Also state that `P::CASE` and `P::f` work through an alias `P`.
8. **Order of definitions.**
   `syntax.md` does not require a definition to come before its use, but `parse_decl` rejects types that are not declared yet.
   - Suggestion: allow any order, including structs that contain a pointer to themselves.
   - Suggestion: an error for structs that contain themselves by value, and for constants or enum values that depend on themselves.
9. **Errors that are only implied.**
   - `break` or `continue` outside a loop.
   - A `S::name` definition that is not a function, or where `S` is not a struct or enum. The parser currently accepts these.
   - Two definitions with the same name in one file.

## Spec: semantics
10. **Arithmetic.**
    What happens on integer overflow, division by zero, shifts by a negative or too large amount, and casts of out-of-range floats to integers?
    - Suggestion: overflow wraps. The others still need a decision.
11. **Evaluation order** of operands, call arguments and the two sides of an assignment.
    - Suggestion: left to right.
12. **Struct layout.**
    Field order, padding, and the size of a struct without fields. `sizeof` and `alignof` depend on this.
    - Suggestion: same as C.
13. **Zero-length arrays.**
    Are `[T; 0]` and `[e; 0]` allowed? `[]` is not.
    - Suggestion: no, the length must be at least 1.
14. **Imports.**
    - What if two imports end in the same name, or an import has the same name as a local definition?
    - Can files import each other?
    - Are the imports of an imported file visible?

## IR
15. **Missing ops.**
    - `PtrDiff` for `p - q`.
    - `return;`: `Return.val` is required, so a `void` function cannot return.
    - `SizeOf`/`AlignOf`, unless they are folded to a constant, which requires item 12.
    - A reference to a `const`: either a new op, or inline its value.

## Implementation
16. **Escape sequences** in character and string literals are not decoded, and nothing checks that the value of `\x…` fits in a `u8`.
17. **`Program` has no `def_mut`**, and `parse_def` needs to take the region out of a definition while it reads `Program`.
18. **Paths into imported files**, e.g. `c::name`, are not resolved, and imports are not parsed. Depends on item 14.
19. **Forward and self references to types** are rejected as unknown types. Depends on item 8.
20. **Array lengths** must be integer literals. The spec allows this restriction, but constant expressions would be nicer. Depends on item 2.

## Docs
21. **`ops.md` is outdated.**
    - Its open questions about `float_lit` and `string_lit` are settled, and the one about `switch` is item 1.
    - It refers to `ir/Operation.h`, `Def.h` and `TypeImpl.h`, which are now Rust files.
    - The ops in bold and "Changes to the Current `OpKind`" list ops that exist by now.
