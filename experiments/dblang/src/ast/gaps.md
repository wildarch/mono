# AST Gaps
What the AST cannot represent yet, compared to [the syntax](../../syntax.md).
Each gap also has a `TODO` in the code.
The ops for statements and expressions in [ops.py](ops.py) are complete; the gaps are in definitions, types and locations.

The suggestions are proposals, not decisions.

## Needed to parse ordinary functions
1. **Paths in types** (`type.rs`).
   `BasicType::Named` holds one identifier, so a type from an imported file, e.g. `c::Point`, cannot be represented.
   - Suggestion: intern paths like function types, and store a reference to the path.
   Daan's comment: what is the maximum possible length of a path?
2. **Parameter names** (`def.rs`).
   `FuncDef` only stores the types of its parameters, but the body refers to them by name.
   - Suggestion: replace `param_types` with a list of parameters that each have a name, type and loc.
   Daan's comment: yes, good idea.

## Needed for the other definitions
3. **Array lengths** (`type.rs`).
   `StorageType::Array.length` is a `usize`, but the grammar allows any expression, e.g. `[u8; SIZE]`.
   `syntax.md` allows an implementation to only accept integer literals, so this can wait.
   - Suggestion: make it a `Value`. Depends on item 4.
   Daan's comment: yes, do it.
4. **One region per definition** (`def.rs`).
   Enums, functions and constants each have their own `region` field. Structs and globals have none, but need one for array lengths.
   - Suggestion: move `region` to `Def`.
   Daan's comment: yes, do it.
5. **Names of member functions** (`def.rs`).
   `Def.name` is a single identifier, so the `S` and `f` of `S::f` cannot be told apart.
   - Suggestion: add an optional parent name to `Def`.
   Daan's comment: why is this a single identifier? Does the lexer not split these up?
6. **Source files and imports** (`mod.rs`).
   Nothing represents a source file, with its imports and definitions.
   - Suggestion: add a `SourceFile` with a list of `Def`s and a list of imports, which each have a path and loc.
   Daan's comment: defer for now, we focus on an AST for individual defs for now.

## Needed for good error messages
7. **Locations of types** (`type.rs`).
   A `Type` has no loc, so an error such as an unknown type can only point at the op or definition that contains it.
   The loc must not take part in interning, because the same function type can occur in many places.
8. **Line and column** (`loc.rs`).
   A `Loc` is a pair of byte offsets, and nothing maps these to a line and column.
   - Suggestion: a table per source file with the offset at which each line starts. Depends on the lexer rewrite, because the current lexer does not produce byte offsets.
