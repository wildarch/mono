# Next Steps for DBLang
## Parsing Full Source Files
A simple implementation drives the lexer until it sees a `def` token, then passes its buffer to `ParseContext::parse_def`.
Additionally, it should parse import statements at the top of the file.

A faster, multi-threaded implementation would require much more work, better to get a simple single-threaded one working first.

## Merge `RegionContext` and `ParseContext`
Right now each `ast::Def` owns a `RegionContext`, but this is not strictly necessary.
We can instead make `ParseContext` own the data vector in `RegionContext` and then eliminate `RegionContext`.

**NOTE:** I am not sure yet if this is a better design. 
Sharing `RegionContext` reduces the size of individual heap allocations, but not sure it really pays off.

## Multi-threaded Parsing
With a `ParseContext` per thread, this is quite easy to do.
The harder part is merging interned state, in particular the interned strings and complex type storage from different threads.

Most likely we will need a partitioned hash table, so we can do a parallel merge.
It may also be possible to combine this with the conversion to IR.

## AST to IR
This is essentially semantic analysis.
Needs to be done in passes:
1. Declarations: process files in import order and definitions in source order.
   Can be done in parallel by analyzing dependencies between files and definitions inside files.

   Handles type resolution (`Named` to `DefRef`) and expands aliases.
   Registers each definition with `Program::add_def`.
   Checks for duplicate names, import conflicts, by-value recursion inside structs.

   An earlier commit already had this bit implemented, but straight from lexed tokens.
2. Constant Expressions: evaluate `const` expressions, enum alternative values, etc.
   Can be restricted to disallow complex expressions, e.g. pointer dereference.
3. Function Bodies: This is the big one.
   Quite a lot of work, but syntax.md and semantics.md already define quite well how this should work.
