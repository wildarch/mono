What would be unclear to someone implementing parse_def from the docs alone

The IR can't express what ops.md says the language needs
1. [FIXED] Control flow. ops.md asks for a step region for loops, break/continue with a target, a Switch op, and If with results plus Yield. The Rust IR has none of these: Loop has only a body, and Break/Continue have no target. Someone starting fresh would have to either extend the IR or invent workarounds like my flag and temporary-variable tricks. This needs a decision.
2. Missing ops:
   - ElemPtr for indexing and pointer arithmetic.
   - PtrDiff for p - q.
   - Something for using a constant or an enum value in an expression.
   - SizeOf/AlignOf, since struct layout isn't known yet.
   - A way to write return;, since Return.val is required.
3. Unclear op meanings.
   - [FIXED] Is Alloca(size) a size in bytes or an element count, and what is its result type?
   - [FIXED] Should allocations go where the let is, or in the entry block?
   - Do the blocks of an If continue to the op after it?
   - [FIXED] Do Break/Continue act on the innermost Loop?
   - Which source span does each op's location cover?
4. No null-pointer constant. [FIXED: Const has isize/usize variants.] Testing a pointer in if (p) or !p means comparing it to zero, and there is no constant to compare against.
5. [FIXED] No way to compare types. Type doesn't implement PartialEq, but rules like "must have the same type" need it.

Spec gaps
6. Enums. Are enum values integers? What type do explicit = Expr values have? Can enums be compared, used in switch, or converted implicitly? Explicit values also have nowhere to be stored in EnumDef, and nothing says when they get parsed.
7. Lvalues. Which expressions can be assigned to: locals, parameters, globals, *p, e.f, e[i]? What does & on a non-lvalue do? The spec also says lvalues are "checked after parsing", which doesn't fit lowering straight to IR.
8. Arrays. Do arrays turn into pointers when used as values? How is the element type of [a, b] worked out when the elements have different types, and what is the type of []? Does the integer-literal limit on array lengths also apply to N in [e; N]?
9. Struct literals. Must every field be given? Is it an error to give a field twice?
10. Methods. Does x.f() pass x or &x? What does p->f() mean?
11. Names. Can a local shadow an outer local or a top-level definition? Is redeclaring a name in the same scope allowed? Which wins when a local and a definition share a name?
12. Function values. Is a func(..) value pointer-sized? Is &f allowed? Can parameters be assigned to, or have their address taken?
13. Statements.
    - Is it an error for a non-void function to reach its end without returning? Or to use return e; in a void function, or return; in a non-void one?
    - Is a += b defined as a = a + b, so u8 += 1 converts back to u8?
    - Do ++/-- work on pointers, floats or bool?
    - [FIXED] Is a let inside one case visible in the next?
14. Small typing gaps. sizeof and alignof presumably return usize, but it isn't written down. Can structs be compared with ==? The new rules imply no.

Implementation gaps outside parse_def
15. Lexer. f32/f64 aren't lexer keywords yet, and parse_type doesn't handle them. Escape sequences in character and string literals are left undecoded. The spec's "checked after lexing" for '\x141' doesn't say who does the check.
16. Plumbing.
    - Program has no def_mut.
    - parse_def needs to take the region out of the definition while it reads Program.
    - parse_file calls parse_def without importing it, so the binary doesn't build.
    - c::name paths into imported files are still a TODO.

Items 1–3 change the design the most; the rest are rules to write down. I'd settle 1–3 next, either by extending ops.py to match ops.md or by declaring the flag-based lowering the official approach.