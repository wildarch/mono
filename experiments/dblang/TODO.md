# TODO
Open issues to resolve before and while implementing `parse_def`.
Suggestions are proposals, not decisions.

## Spec: needed for `parse_def`
1. [FIXED: each case is a block, `SwitchCase = SwitchLabel+ Block;`.] **Scope of a `switch` case.**
   A `let` is in scope until the end of the enclosing block, but the statements of a case are not a `Block`, so `syntax.md` makes it visible in later cases.
   `src/ir/ops.md` says that it is scoped to its case.
   The lifetime of array literals, "until the end of the enclosing block", has the same problem.
2. [FIXED: defined in `const.md`, separate from the syntax and checked in a pass after parsing: any expression that does not call a function, read a local or global, inspect an address, or read memory other than that of a literal.] **Constant expressions are not defined.**
   `const` values, enum values, `case` labels and array sizes all need them.
3. [FIXED: it is converted like the initializer of a `let` with a type.] **Implicit conversion of `const` values.**
   The value of a `const` is not in the list of places where implicit conversion happens, so `const: u8 { 1 }` is an error as written.
4. [FIXED: defined in `syntax.md` under Casts: identity, arithmetic ↔ arithmetic, pointer ↔ pointer, pointer ↔ integer and enum ↔ integer, and nothing else.] **Allowed explicit casts.**
   Only casts between enums and integers are fully specified.
   - What about pointer ↔ integer, enum ↔ `bool`/float, and structs?
   - Suggestion: allow arithmetic ↔ arithmetic, pointer ↔ pointer, pointer ↔ integer and enum ↔ integer, and nothing else.
5. [FIXED: the operands of `%`, `&`, `^`, `|`, `~`, `<<` and `>>` must be integers or `bool`; a float is an error.] **Float operands of integer operators.**
   Nothing rules out floats for `%`, `&`, `^`, `|`, `~`, `<<` and `>>`, and the usual arithmetic conversions seem to allow `1.0 & 2`.
   - Suggestion: an error for all of them.
6. [FIXED: integers and enums only, without promotion; integer `case` values are converted to the type of the `switch` and must fit; duplicate values and multiple `default`s are errors.] **`switch` rules.**
   - Which types can be switched on? Suggestion: integers and enums.
   - How are the `case` values of an integer `switch` converted?
   - Are duplicate `case` values and multiple `default`s errors? Suggestion: yes, both.
7. [FIXED: only types (`AliasDef = "alias" Type;`); an alias is the same type, and `P::CASE` and `P::f` work through an alias of a struct or enum.] **What an alias can refer to.**
   `syntax.md` allows any definition, but `parse_alias` and `AliasDef` only support types.
   - Suggestion: only types. Also state that `P::CASE` and `P::f` work through an alias `P`.
8. [FIXED: a definition named in a declaration (types of fields, aliases, function signatures, constants and globals) must come earlier in the file, except that a struct can point to itself; names in expressions can be in any order; self-dependent constants and enum values are errors.] **Order of definitions.**
   `syntax.md` does not require a definition to come before its use, but `parse_decl` rejects types that are not declared yet.
   - Suggestion: allow any order, including structs that contain a pointer to themselves.
   - Suggestion: an error for structs that contain themselves by value, and for constants or enum values that depend on themselves.
9. [FIXED: all three are stated in `syntax.md`. `parse_decl` now rejects `S::name` for non-functions and when `S` is a function, constant or global; a missing `S` and `break`/`continue` outside a loop are left to `parse_def`.] **Errors that are only implied.**
   - `break` or `continue` outside a loop.
   - A `S::name` definition that is not a function, or where `S` is not a struct or enum. The parser currently accepts these.
   - Two definitions with the same name in one file.

## Spec: semantics
10. [FIXED: defined in `semantics.md`, same as C: unsigned overflow wraps; signed overflow, integer division by zero, invalid shifts and out-of-range float to integer casts are undefined behavior, and an error in a constant expression.] **Arithmetic.**
    What happens on integer overflow, division by zero, shifts by a negative or too large amount, and casts of out-of-range floats to integers?
    - Suggestion: overflow wraps. The others still need a decision.
11. [FIXED: defined in `semantics.md`, same as C: unspecified, except for `&&`, `||` and `?:`.] **Evaluation order** of operands, call arguments and the two sides of an assignment.
    - Suggestion: left to right.
12. [FIXED: defined in `semantics.md`, same as the C ABI of the target; a struct without fields has size 0 and alignment 1, as in GCC and Clang.] **Struct layout.**
    Field order, padding, and the size of a struct without fields. `sizeof` and `alignof` depend on this.
    - Suggestion: same as C.
13. [FIXED: not allowed, the length must be at least 1.] **Zero-length arrays.**
    Are `[T; 0]` and `[e; 0]` allowed? `[]` is not.
    - Suggestion: no, the length must be at least 1.
14. [FIXED: defined in `syntax.md` under Source Files: two imports with the same name, an import with the name of a local definition, and import cycles are errors; the imports of an imported file are not visible, but its aliases are, including aliases of types that it imports.] **Imports.**
    - What if two imports end in the same name, or an import has the same name as a local definition?
    - Can files import each other?
    - Are the imports of an imported file visible?

## IR
15. **Missing ops.**
    - [FIXED: added.] `PtrDiff` for `p - q`.
    - [FIXED: `Return.val` is now optional.] `return;`: `Return.val` is required, so a `void` function cannot return.
    - [FIXED: added.] `SizeOf`/`AlignOf`, unless they are folded to a constant, which requires item 12.
    - [FIXED: added `ConstRef`.] A reference to a `const`: either a new op, or inline its value.

## Implementation
16. [FIXED: `decode_char` and `decode_string` in `parse/literal.rs`, to be called by `parse_def`; a value that does not fit is an error.] **Escape sequences** in character and string literals were not decoded, and nothing checked that the value of `\x…` fits in a `u8`.
17. [FIXED: added; `parse_def` can `std::mem::replace` the region with an empty one and put it back when done.] **`Program` has no `def_mut`**, and `parse_def` needs to take the region out of a definition while it reads `Program`.
18. [FIXED: `parse/loader.rs` loads the imported files and parses their declarations first; names are scoped per file. Import paths must consist of identifiers, and the project root is `--root` or the working directory, both now in `syntax.md`. Paths in expressions are left to `parse_def`, which can use `parse_def_path`.] **Paths into imported files**, e.g. `c::name`, are not resolved, and imports are not parsed. Depends on item 14.
19. [FIXED: the fields of a struct can refer to the struct itself; containing itself by value is an error, but a function pointer can take or return it by value.] **Self references in structs**, e.g. `next: *Node` inside `Node`, were rejected as unknown types, although item 8 allows them through a pointer.
20. [DEFERRED: array lengths stay integer literals for now, which `syntax.md` allows.] **Array lengths** must be integer literals. The spec allows this restriction, but constant expressions would be nicer. Depends on item 2.

## Docs
21. [FIXED: `src/ir/ops.md` now describes the ops in `src/ir/ops.py`, under the same names.] **`src/ir/ops.md` is outdated.**
    - Its open questions about `float_lit` and `string_lit` are settled.
    - It refers to `ir/Operation.h`, `Def.h` and `TypeImpl.h`, which are now Rust files.
    - The ops in bold and "Changes to the Current `OpKind`" list ops that exist by now.
