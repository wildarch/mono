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
   - [FIXED] Do the blocks of an If continue to the op after it?
   - [FIXED] Do Break/Continue act on the innermost Loop?
   - [FIXED] Which source span does each op's location cover?
4. [FIXED: Const has a Null variant, and the language a null keyword.] No null-pointer constant. Testing a pointer in if (p) or !p means comparing it to zero, and there is no constant to compare against.
5. [FIXED] No way to compare types. Type doesn't implement PartialEq, but rules like "must have the same type" need it.

Spec gaps
6. Enums.
   - [FIXED: they are represented as u32, but every enum is a distinct type.] Are enum values integers?
   - [FIXED: any integer type, as long as the value fits in a u32.] What type do explicit = Expr values have?
   - [FIXED: == and != within the same enum type, switch, and explicit casts only.] Can enums be compared, used in switch, or converted implicitly?
   - [FIXED: in EnumAlt.value, which parse_def fills in after all declarations are parsed.] Explicit values have nowhere to be stored in EnumDef, and nothing says when they get parsed.
7. Lvalues.
   - [FIXED: all of them, with e.f and e[i] on an array only if e is an lvalue.] Which expressions can be assigned to: locals, parameters, globals, *p, e.f, e[i]?
   - [FIXED: it is an error.] What does & on a non-lvalue do?
   - [FIXED: removed.] The spec also says lvalues are "checked after parsing", which doesn't fit lowering straight to IR.
8. Arrays.
   - [FIXED: yes, except for the operand of &, the e in e[i], and array literals that initialize or are assigned to an array.] Do arrays turn into pointers when used as values?
   - [FIXED: it is an error, all elements must have the same type.] How is the element type of [a, b] worked out when the elements have different types?
   - [FIXED: empty array literals are not allowed.] What is the type of []?
   - [FIXED: yes.] Does the integer-literal limit on array lengths also apply to N in [e; N]?
9. Struct literals.
   - [FIXED: yes, in declaration order.] Must every field be given?
   - [FIXED: yes.] Is it an error to give a field twice?
10. Methods.
    - [FIXED: &x, so x must be an lvalue.] Does x.f() pass x or &x?
    - [FIXED: it calls f with p as the first argument.] What does p->f() mean?
    - [FIXED: defining such a member function is an error.] If a struct has both a field f (a function pointer) and a member function f, which one does x.f() call? Or is that an error?
11. Names.
    - [FIXED: yes, both.] Can a local shadow an outer local or a top-level definition?
    - [FIXED: yes, it introduces a new variable.] Is redeclaring a name in the same scope allowed?
    - [FIXED: the local.] Which wins when a local and a definition share a name?
12. Function values.
    - [FIXED: functions are not values, only function pointers (*func(..)) are.] Is a func(..) value pointer-sized?
    - [FIXED: &f creates a function pointer.] Is &f allowed?
    - [FIXED: parameters behave like let bindings, so both are allowed.] Can parameters be assigned to, or have their address taken?
13. Statements.
    - [FIXED: yes, if it can do so according to the rules for statements that always return.] Is it an error for a non-void function to reach its end without returning?
    - [FIXED: yes, both.] Is it an error to use return e; in a void function, or return; in a non-void one?
    - [FIXED: yes, but a is evaluated only once.] Is a += b defined as a = a + b, so u8 += 1 converts back to u8?
    - [FIXED: only on integers and pointers.] Do ++/-- work on pointers, floats or bool?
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