use std::collections::HashSet;

use crate::ast::{
    IStr, Loc, LocType, RegionContext, StorageType, Type, Value,
    def::{
        AliasDef, ConstDef, Def, DefKind, EnumAlt, EnumDef, FuncDef, FuncParam, GlobalDef,
        StructDef, StructField,
    },
    intern::StringInterner,
    lexer::{LexError, Token, TokenKind},
    r#type::{BasicType, ComplexTypeStorage, FunctionTypeInfo},
};

pub struct ParseContext {
    pub strings: StringInterner,
    pub type_storage: ComplexTypeStorage,
}

// TODO: Make ParseResult/ParseError at crate::ast level and use in lexer and parser
type ParseError = LexError;
type ParseResult<T> = Result<T, ParseError>;

impl ParseContext {
    /// Parses a single definition.
    ///
    /// `tokens` must be exactly the tokens of the definition, starting with `TokenKind::Def` and
    /// without a `TokenKind::Eof`. Panics if it is empty.
    pub fn parse_def(&mut self, source_file: IStr, tokens: &[Token]) -> ParseResult<Def> {
        // Errors we check for at parse time, besides violations of the grammar:
        // - Duplicate struct fields/enum alternatives
        // - Duplicate parameters in a function type/def
        // - Definitions with a two-part name that are not functions
        // other checks are deferred until after parsing
        assert!(!tokens.is_empty(), "a definition has at least one token");
        let parser = Parser {
            ctx: self,
            tokens,
            pos: 0,
            region: RegionContext::new(),
        };
        parser.parse_def(source_file)
    }
}

type BuildBinary = fn(&mut RegionContext, Loc, Value, Value) -> Value;
type BuildUnary = fn(&mut RegionContext, Loc, Value) -> Value;

/// The lowest precedence of a binary operator. Only `?:` binds less tightly.
const MIN_BINARY_PREC: u8 = 2;

/// The precedence of a binary operator, as in `syntax.md`. All of them are left-associative.
fn binary_op(kind: TokenKind) -> Option<(u8, BuildBinary)> {
    Some(match kind {
        TokenKind::Asterisk => (11, RegionContext::build_mul),
        TokenKind::Slash => (11, RegionContext::build_div),
        TokenKind::Percent => (11, RegionContext::build_rem),
        TokenKind::Plus => (10, RegionContext::build_add),
        TokenKind::Minus => (10, RegionContext::build_sub),
        TokenKind::LShift => (9, RegionContext::build_shift_left),
        TokenKind::RShift => (9, RegionContext::build_shift_right),
        TokenKind::LAngle => (8, RegionContext::build_lt),
        TokenKind::RAngle => (8, RegionContext::build_gt),
        TokenKind::Leq => (8, RegionContext::build_le),
        TokenKind::Geq => (8, RegionContext::build_ge),
        TokenKind::Equal => (7, RegionContext::build_eq),
        TokenKind::NotEqual => (7, RegionContext::build_ne),
        TokenKind::Ampersand => (6, RegionContext::build_bit_and),
        TokenKind::Caret => (5, RegionContext::build_bit_xor),
        TokenKind::Pipe => (4, RegionContext::build_bit_or),
        TokenKind::DAmpersand => (3, RegionContext::build_and),
        TokenKind::DPipe => (MIN_BINARY_PREC, RegionContext::build_or),
        _ => return None,
    })
}

fn unary_op(kind: TokenKind) -> Option<BuildUnary> {
    Some(match kind {
        TokenKind::Ampersand => RegionContext::build_addr_of,
        TokenKind::Asterisk => RegionContext::build_deref,
        TokenKind::Plus => RegionContext::build_plus,
        TokenKind::Minus => RegionContext::build_neg,
        TokenKind::Tilde => RegionContext::build_bit_not,
        TokenKind::Exclamation => RegionContext::build_not,
        _ => return None,
    })
}

fn assign_op(kind: TokenKind) -> Option<BuildBinary> {
    Some(match kind {
        TokenKind::Assign => RegionContext::build_assign,
        TokenKind::AsteriskAssign => RegionContext::build_mul_assign,
        TokenKind::SlashAssign => RegionContext::build_div_assign,
        TokenKind::PercentAssign => RegionContext::build_rem_assign,
        TokenKind::PlusAssign => RegionContext::build_add_assign,
        TokenKind::MinusAssign => RegionContext::build_sub_assign,
        TokenKind::LShiftAssign => RegionContext::build_shift_left_assign,
        TokenKind::RShiftAssign => RegionContext::build_shift_right_assign,
        TokenKind::AmpersandAssign => RegionContext::build_bit_and_assign,
        TokenKind::CaretAssign => RegionContext::build_bit_xor_assign,
        TokenKind::PipeAssign => RegionContext::build_bit_or_assign,
        _ => return None,
    })
}

fn primitive_type(kind: TokenKind) -> Option<BasicType> {
    Some(match kind {
        TokenKind::Bool => BasicType::Bool,
        TokenKind::I8 => BasicType::I8,
        TokenKind::I16 => BasicType::I16,
        TokenKind::I32 => BasicType::I32,
        TokenKind::I64 => BasicType::I64,
        TokenKind::I128 => BasicType::I128,
        TokenKind::Isize => BasicType::Isize,
        TokenKind::U8 => BasicType::U8,
        TokenKind::U16 => BasicType::U16,
        TokenKind::U32 => BasicType::U32,
        TokenKind::U64 => BasicType::U64,
        TokenKind::U128 => BasicType::U128,
        TokenKind::Usize => BasicType::Usize,
        TokenKind::F32 => BasicType::F32,
        TokenKind::F64 => BasicType::F64,
        _ => return None,
    })
}

/// Recursive descent parser over the tokens of one definition.
///
/// Every `parse_*` method starts at the first token of its grammar rule, and ends just past the
/// last one.
struct Parser<'c, 't> {
    ctx: &'c mut ParseContext,
    /// Never empty.
    tokens: &'t [Token],
    pos: usize,
    /// The region of the definition.
    region: RegionContext,
}

impl Parser<'_, '_> {
    fn peek(&self) -> Option<TokenKind> {
        self.tokens.get(self.pos).map(|t| t.kind)
    }

    /// Consumes the next token if it is `kind`.
    fn try_eat(&mut self, kind: TokenKind) -> bool {
        let found = self.peek() == Some(kind);
        if found {
            self.pos += 1;
        }
        found
    }

    /// Consumes the next token, which must be `kind`.
    fn expect(&mut self, kind: TokenKind) -> ParseResult<()> {
        if self.try_eat(kind) {
            Ok(())
        } else {
            Err(self.unexpected(kind.name()))
        }
    }

    fn expect_ident(&mut self) -> ParseResult<IStr> {
        let Some(TokenKind::Ident(name)) = self.peek() else {
            return Err(self.unexpected("IDENT"));
        };
        self.pos += 1;
        Ok(name)
    }

    /// The location of the next token, or just past the last token if there is none.
    fn cur_loc(&self) -> Loc {
        self.tokens.get(self.pos).map_or_else(
            || {
                let end = self.tokens[self.tokens.len() - 1].loc.end;
                Loc { start: end, end }
            },
            |t| t.loc,
        )
    }

    /// The location of all tokens from position `start` up to the current one, which is excluded.
    fn loc_from(&self, start: usize) -> Loc {
        debug_assert!(start < self.pos);
        Loc {
            start: self.tokens[start].loc.start,
            end: self.tokens[self.pos - 1].loc.end,
        }
    }

    /// Error at the next token, or at the end of the definition.
    fn error_here(&self, message: impl Into<String>) -> ParseError {
        ParseError {
            loc: self.cur_loc(),
            message: message.into(),
        }
    }

    fn unexpected(&self, expected: &str) -> ParseError {
        self.error_here(match self.peek() {
            Some(kind) => format!("expected {expected}, found {kind}"),
            None => format!("expected {expected}, found end of definition"),
        })
    }

    /// Parses an identifier that must not be in `names` yet, and adds it.
    /// `what` describes the identifier in the error message.
    fn parse_unique_ident(&mut self, names: &mut HashSet<IStr>, what: &str) -> ParseResult<IStr> {
        let loc = self.cur_loc();
        let name = self.expect_ident()?;
        if !names.insert(name) {
            return Err(ParseError {
                loc,
                message: format!("duplicate {what} '{}'", self.ctx.strings.get(name)),
            });
        }
        Ok(name)
    }

    /// Parses a possibly empty comma-separated list of items, up to and including `close`.
    /// A trailing comma is allowed.
    fn parse_list(
        &mut self,
        close: TokenKind,
        mut item: impl FnMut(&mut Self) -> ParseResult<()>,
    ) -> ParseResult<()> {
        while !self.try_eat(close) {
            item(self)?;
            if !self.try_eat(TokenKind::Comma) {
                return self.expect(close);
            }
        }
        Ok(())
    }

    // Definitions

    /// Def = "def" (ident "::")? ident "=" AnyDef;
    fn parse_def(mut self, source_file: IStr) -> ParseResult<Def> {
        self.expect(TokenKind::Def)?;
        let name_start = self.pos;
        let mut name = self.expect_ident()?;
        let mut parent = None;
        if self.try_eat(TokenKind::DColon) {
            parent = Some(name);
            name = self.expect_ident()?;
        }
        let name_loc = self.loc_from(name_start);
        self.expect(TokenKind::Assign)?;

        let kind = match self.peek() {
            Some(TokenKind::Struct) => DefKind::Struct(self.parse_struct()?),
            Some(TokenKind::Enum) => DefKind::Enum(self.parse_enum()?),
            Some(TokenKind::Alias) => DefKind::Alias(self.parse_alias()?),
            Some(TokenKind::Func) => DefKind::Func(self.parse_func()?),
            Some(TokenKind::Const) => DefKind::Const(self.parse_const()?),
            Some(TokenKind::Global) => DefKind::Global(self.parse_global()?),
            _ => return Err(self.unexpected("definition kind")),
        };
        if let Some(token) = self.peek() {
            return Err(self.error_here(format!("unexpected {token} after end of definition")));
        }
        if let Some(parent) = parent
            && !matches!(kind, DefKind::Func(_))
        {
            let strings = &self.ctx.strings;
            return Err(ParseError {
                loc: name_loc,
                message: format!(
                    "cannot define '{}::{}', because only a function can have a name with '::'",
                    strings.get(parent),
                    strings.get(name)
                ),
            });
        }

        Ok(Def {
            source_file,
            loc: self.loc_from(0),
            parent,
            name,
            name_loc,
            region: self.region,
            kind,
        })
    }

    /// StructDef = "struct" "{" StructFields? "}";
    /// StructFields = StructField ("," StructField)* ","?;
    /// StructField = ident ":" StorageType;
    fn parse_struct(&mut self) -> ParseResult<StructDef> {
        self.expect(TokenKind::Struct)?;
        self.expect(TokenKind::LBrace)?;
        let mut names = HashSet::new();
        let mut fields = Vec::new();
        self.parse_list(TokenKind::RBrace, |p| {
            let name = p.parse_unique_ident(&mut names, "field")?;
            p.expect(TokenKind::Colon)?;
            let field_type = p.parse_storage_type()?;
            fields.push(StructField { name, field_type });
            Ok(())
        })?;
        Ok(StructDef { fields })
    }

    /// EnumDef = "enum" "{" EnumAlt ("," EnumAlt)* ","? "}";
    /// EnumAlt = ident ("=" Expr)?;
    fn parse_enum(&mut self) -> ParseResult<EnumDef> {
        self.expect(TokenKind::Enum)?;
        self.expect(TokenKind::LBrace)?;
        if self.peek() == Some(TokenKind::RBrace) {
            return Err(self.error_here("enum must have at least one alternative"));
        }
        let mut names = HashSet::new();
        let mut alts = Vec::new();
        self.parse_list(TokenKind::RBrace, |p| {
            let start = p.pos;
            let name = p.parse_unique_ident(&mut names, "enum alternative")?;
            let value = if p.try_eat(TokenKind::Assign) {
                Some(p.parse_expr()?)
            } else {
                None
            };
            let loc = p.loc_from(start);
            alts.push(EnumAlt { name, value, loc });
            Ok(())
        })?;
        Ok(EnumDef { alts })
    }

    /// AliasDef = "alias" Type;
    fn parse_alias(&mut self) -> ParseResult<AliasDef> {
        self.expect(TokenKind::Alias)?;
        let aliased = self.parse_loc_type()?;
        Ok(AliasDef { aliased })
    }

    /// FuncDef = "func" "(" FuncParams? ")" ("->" ReturnType)? Block;
    fn parse_func(&mut self) -> ParseResult<FuncDef> {
        let (params, return_type) = self.parse_func_signature()?;
        let body = self.parse_block()?;
        Ok(FuncDef {
            params,
            return_type,
            body,
        })
    }

    /// "func" "(" FuncParams? ")" ("->" ReturnType)?
    ///
    /// FuncParams = FuncParam ("," FuncParam)* ","?;
    /// FuncParam = ident ":" Type;
    /// ReturnType = Type | "void";
    fn parse_func_signature(&mut self) -> ParseResult<(Vec<FuncParam>, Option<LocType>)> {
        self.expect(TokenKind::Func)?;
        self.expect(TokenKind::LParen)?;
        let mut names = HashSet::new();
        let mut params = Vec::new();
        self.parse_list(TokenKind::RParen, |p| {
            let start = p.pos;
            let name = p.parse_unique_ident(&mut names, "parameter")?;
            p.expect(TokenKind::Colon)?;
            let typ = p.parse_type()?;
            let loc = p.loc_from(start);
            params.push(FuncParam { name, typ, loc });
            Ok(())
        })?;
        let return_type = if self.try_eat(TokenKind::Arrow) && !self.try_eat(TokenKind::Void) {
            Some(self.parse_loc_type()?)
        } else {
            None
        };
        Ok((params, return_type))
    }

    /// ConstDef = "const" ":" Type "{" Expr "}";
    fn parse_const(&mut self) -> ParseResult<ConstDef> {
        self.expect(TokenKind::Const)?;
        self.expect(TokenKind::Colon)?;
        let typ = self.parse_loc_type()?;
        self.expect(TokenKind::LBrace)?;
        let value = self.parse_expr()?;
        self.expect(TokenKind::RBrace)?;
        Ok(ConstDef { typ, value })
    }

    /// GlobalDef = "global" ":" StorageType;
    fn parse_global(&mut self) -> ParseResult<GlobalDef> {
        self.expect(TokenKind::Global)?;
        self.expect(TokenKind::Colon)?;
        let typ = self.parse_storage_type()?;
        Ok(GlobalDef { typ })
    }

    // Types

    /// StorageType = Type | StorageArray;
    /// StorageArray = "[" Type ";" Expr "]";
    fn parse_storage_type(&mut self) -> ParseResult<StorageType> {
        if !self.try_eat(TokenKind::LSBracket) {
            return Ok(StorageType::Value(self.parse_loc_type()?));
        }
        let elem_type = self.parse_loc_type()?;
        self.expect(TokenKind::Semi)?;
        let length = self.parse_expr()?;
        self.expect(TokenKind::RSBracket)?;
        Ok(StorageType::Array { elem_type, length })
    }

    fn parse_loc_type(&mut self) -> ParseResult<LocType> {
        let start = self.pos;
        let typ = self.parse_type()?;
        Ok(LocType {
            typ,
            loc: self.loc_from(start),
        })
    }

    /// Type = TypePrimitive | TypeDef | TypePointer;
    /// TypePointer = "*" (Type | TypeFunction | "void");
    fn parse_type(&mut self) -> ParseResult<Type> {
        let mut pointer_depth = 0;
        while self.try_eat(TokenKind::Asterisk) {
            pointer_depth += 1;
        }

        let basic_type = match self.peek() {
            Some(TokenKind::Ident(_)) => self.parse_named_type()?,
            Some(TokenKind::Func) if pointer_depth > 0 => self.parse_func_type()?,
            Some(TokenKind::Void) if pointer_depth > 0 => {
                self.pos += 1;
                BasicType::Void
            }
            Some(TokenKind::Func) => {
                return Err(self
                    .error_here("a function is not a value, use a function pointer '*func(...)'"));
            }
            Some(TokenKind::Void) => {
                return Err(self.error_here("'void' can only be a return type or behind a pointer"));
            }
            Some(TokenKind::LSBracket) => {
                return Err(self.error_here(
                    "only a struct field or global can be an array, and arrays cannot be nested",
                ));
            }
            kind => {
                let Some(primitive) = kind.and_then(primitive_type) else {
                    return Err(self.unexpected("type"));
                };
                self.pos += 1;
                primitive
            }
        };
        Ok(Type {
            basic_type,
            pointer_depth,
        })
    }

    /// TypeDef = DefRef;
    ///
    /// A path of more than two identifiers is never a type, see `BasicType::Named`.
    fn parse_named_type(&mut self) -> ParseResult<BasicType> {
        let start = self.pos;
        let mut name = self.expect_ident()?;
        let mut import = None;
        if self.try_eat(TokenKind::DColon) {
            import = Some(name);
            name = self.expect_ident()?;
        }
        if self.peek() == Some(TokenKind::DColon) {
            while self.try_eat(TokenKind::DColon) {
                self.expect_ident()?;
            }
            return Err(ParseError {
                loc: self.loc_from(start),
                message: "a type is named by at most an import and a definition".to_string(),
            });
        }
        Ok(BasicType::Named { import, name })
    }

    /// TypeFunction = "func" "(" FuncParams? ")" ("->" ReturnType)?;
    fn parse_func_type(&mut self) -> ParseResult<BasicType> {
        let (params, output) = self.parse_func_signature()?;
        let info = FunctionTypeInfo {
            inputs: params.iter().map(|p| p.typ).collect(),
            output: output.map(|t| t.typ),
        };
        Ok(BasicType::Function(
            self.ctx.type_storage.get_or_intern_func(&info),
        ))
    }

    // Statements
    //
    // The location of a statement does not include the semicolon after it.

    /// Block = "{" Stmt* "}";
    fn parse_block(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        self.expect(TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while !self.try_eat(TokenKind::RBrace) {
            if self.peek().is_none() {
                return Err(self.unexpected("statement or RBRACE"));
            }
            stmts.push(self.parse_stmt()?);
        }
        let loc = self.loc_from(start);
        Ok(self.region.build_block(loc, &stmts))
    }

    /// Stmt = SimpleStmt ";" | Block | IfStmt | SwitchStmt | WhileStmt | DoWhileStmt | ForStmt
    ///      | "return" Expr? ";" | "break" ";" | "continue" ";";
    fn parse_stmt(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        let stmt = match self.peek() {
            Some(TokenKind::LBrace) => return self.parse_block(),
            Some(TokenKind::If) => return self.parse_if(),
            Some(TokenKind::Switch) => return self.parse_switch(),
            Some(TokenKind::While) => return self.parse_while(),
            Some(TokenKind::For) => return self.parse_for(),
            Some(TokenKind::Do) => self.parse_do_while()?,
            Some(TokenKind::Return) => {
                self.pos += 1;
                let val = self.parse_unless(TokenKind::Semi, Self::parse_expr)?;
                let loc = self.loc_from(start);
                self.region.build_return(loc, val)
            }
            Some(TokenKind::Break) => {
                self.pos += 1;
                self.region.build_break(self.loc_from(start))
            }
            Some(TokenKind::Continue) => {
                self.pos += 1;
                self.region.build_continue(self.loc_from(start))
            }
            _ => self.parse_simple_stmt()?,
        };
        self.expect(TokenKind::Semi)?;
        Ok(stmt)
    }

    /// Parses an optional item, which is absent if the next token is `end`. Does not consume `end`.
    fn parse_unless(
        &mut self,
        end: TokenKind,
        parse: fn(&mut Self) -> ParseResult<Value>,
    ) -> ParseResult<Option<Value>> {
        if self.peek() == Some(end) {
            return Ok(None);
        }
        parse(self).map(Some)
    }

    /// SimpleStmt = LetDecl | Expr | Expr AssignOp Expr | Expr ("++" | "--");
    fn parse_simple_stmt(&mut self) -> ParseResult<Value> {
        if self.peek() == Some(TokenKind::Let) {
            return self.parse_let();
        }

        let start = self.pos;
        let target = self.parse_expr()?;
        if let Some(build) = self.peek().and_then(assign_op) {
            self.pos += 1;
            let value = self.parse_expr()?;
            let loc = self.loc_from(start);
            Ok(build(&mut self.region, loc, target, value))
        } else if self.try_eat(TokenKind::DPlus) {
            let loc = self.loc_from(start);
            Ok(self.region.build_increment(loc, target))
        } else if self.try_eat(TokenKind::DMinus) {
            let loc = self.loc_from(start);
            Ok(self.region.build_decrement(loc, target))
        } else {
            Ok(target)
        }
    }

    /// LetDecl = "let" ident (":" Type)? "=" Expr;
    fn parse_let(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        self.expect(TokenKind::Let)?;
        let name = self.expect_ident()?;
        let typ = if self.try_eat(TokenKind::Colon) {
            Some(self.parse_type()?)
        } else {
            None
        };
        self.expect(TokenKind::Assign)?;
        let init = self.parse_expr()?;
        let loc = self.loc_from(start);
        Ok(self.region.build_let(loc, name, typ, init))
    }

    /// "(" Expr ")"
    fn parse_paren_expr(&mut self) -> ParseResult<Value> {
        self.expect(TokenKind::LParen)?;
        let expr = self.parse_expr()?;
        self.expect(TokenKind::RParen)?;
        Ok(expr)
    }

    /// IfStmt = "if" "(" Expr ")" Block ("else" (IfStmt | Block))?;
    fn parse_if(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        self.expect(TokenKind::If)?;
        let cond = self.parse_paren_expr()?;
        let if_branch = self.parse_block()?;
        let else_branch = if !self.try_eat(TokenKind::Else) {
            None
        } else if self.peek() == Some(TokenKind::If) {
            Some(self.parse_if()?)
        } else {
            Some(self.parse_block()?)
        };
        let loc = self.loc_from(start);
        Ok(self.region.build_if(loc, cond, if_branch, else_branch))
    }

    /// SwitchStmt = "switch" "(" Expr ")" "{" SwitchCase* "}";
    fn parse_switch(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        self.expect(TokenKind::Switch)?;
        let value = self.parse_paren_expr()?;
        self.expect(TokenKind::LBrace)?;
        let mut cases = Vec::new();
        while !self.try_eat(TokenKind::RBrace) {
            cases.push(self.parse_switch_case()?);
        }
        let loc = self.loc_from(start);
        Ok(self.region.build_switch(loc, value, &cases))
    }

    /// SwitchCase = SwitchLabel+ Block;
    /// SwitchLabel = "case" Expr ":" | "default" ":";
    fn parse_switch_case(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        let mut labels = Vec::new();
        loop {
            let label_start = self.pos;
            if self.try_eat(TokenKind::Case) {
                labels.push(self.parse_expr()?);
            } else if self.try_eat(TokenKind::Default) {
                let loc = self.loc_from(label_start);
                labels.push(self.region.build_default_label(loc));
            } else {
                break;
            }
            self.expect(TokenKind::Colon)?;
        }
        if labels.is_empty() {
            return Err(self.unexpected("CASE, DEFAULT or RBRACE"));
        }
        let body = self.parse_block()?;
        let loc = self.loc_from(start);
        Ok(self.region.build_switch_case(loc, body, &labels))
    }

    /// WhileStmt = "while" "(" Expr ")" Block;
    fn parse_while(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        self.expect(TokenKind::While)?;
        let cond = self.parse_paren_expr()?;
        let body = self.parse_block()?;
        let loc = self.loc_from(start);
        Ok(self.region.build_while(loc, cond, body))
    }

    /// DoWhileStmt = "do" Block "while" "(" Expr ")" ";";
    ///
    /// The caller must parse the semicolon.
    fn parse_do_while(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        self.expect(TokenKind::Do)?;
        let body = self.parse_block()?;
        self.expect(TokenKind::While)?;
        let cond = self.parse_paren_expr()?;
        let loc = self.loc_from(start);
        Ok(self.region.build_do_while(loc, body, cond))
    }

    /// ForStmt = "for" "(" SimpleStmt? ";" Expr? ";" SimpleStmt? ")" Block;
    fn parse_for(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        self.expect(TokenKind::For)?;
        self.expect(TokenKind::LParen)?;
        let init = self.parse_unless(TokenKind::Semi, Self::parse_simple_stmt)?;
        self.expect(TokenKind::Semi)?;
        let cond = self.parse_unless(TokenKind::Semi, Self::parse_expr)?;
        self.expect(TokenKind::Semi)?;
        let step = self.parse_unless(TokenKind::RParen, Self::parse_simple_stmt)?;
        self.expect(TokenKind::RParen)?;
        let body = self.parse_block()?;
        let loc = self.loc_from(start);
        Ok(self.region.build_for(loc, init, cond, step, body))
    }

    // Expressions
    //
    // Locations are based on token positions instead of the locations of the operands, because
    // those do not include any parentheses around the operand.

    /// Parses any `Expr`, including the operator with the lowest precedence:
    ///
    /// Expr "?" Expr ":" Expr [assoc=right, prec=1]
    fn parse_expr(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        let cond = self.parse_binary(MIN_BINARY_PREC)?;
        if !self.try_eat(TokenKind::QMark) {
            return Ok(cond);
        }
        let if_true = self.parse_expr()?;
        self.expect(TokenKind::Colon)?;
        let if_false = self.parse_expr()?;
        let loc = self.loc_from(start);
        Ok(self.region.build_conditional(loc, cond, if_true, if_false))
    }

    /// Parses an expression with only binary operators of at least precedence `min_prec`, outside
    /// of any brackets.
    fn parse_binary(&mut self, min_prec: u8) -> ParseResult<Value> {
        let start = self.pos;
        let mut lhs = self.parse_unary()?;
        while let Some((prec, build)) = self.peek().and_then(binary_op)
            && prec >= min_prec
        {
            self.pos += 1;
            // An operator with the same precedence is left for the next iteration.
            let rhs = self.parse_binary(prec + 1)?;
            let loc = self.loc_from(start);
            lhs = build(&mut self.region, loc, lhs, rhs);
        }
        Ok(lhs)
    }

    /// ("&" | "*" | "+" | "-" | "~" | "!") Expr [assoc=right, prec=12]
    fn parse_unary(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        let Some(build) = self.peek().and_then(unary_op) else {
            return self.parse_postfix();
        };
        self.pos += 1;
        let input = self.parse_unary()?;
        let loc = self.loc_from(start);
        Ok(build(&mut self.region, loc, input))
    }

    /// Expr "[" Expr "]"        [assoc=left, prec=13]
    /// Expr "(" CallArgs? ")"   [assoc=left, prec=13]
    /// Expr ("." | "->") ident  [assoc=left, prec=13]
    fn parse_postfix(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        let mut expr = self.parse_atom()?;
        loop {
            if self.try_eat(TokenKind::LSBracket) {
                let index = self.parse_expr()?;
                self.expect(TokenKind::RSBracket)?;
                let loc = self.loc_from(start);
                expr = self.region.build_index(loc, expr, index);
            } else if self.try_eat(TokenKind::LParen) {
                let args = self.parse_call_args()?;
                let loc = self.loc_from(start);
                expr = self.region.build_call(loc, expr, &args);
            } else if self.try_eat(TokenKind::Dot) {
                let name = self.expect_ident()?;
                let loc = self.loc_from(start);
                expr = self.region.build_member(loc, expr, name);
            } else if self.try_eat(TokenKind::Arrow) {
                let name = self.expect_ident()?;
                let loc = self.loc_from(start);
                expr = self.region.build_ptr_member(loc, expr, name);
            } else {
                return Ok(expr);
            }
        }
    }

    /// CallArgs? ")" where CallArgs = Expr ("," Expr)*;
    ///
    /// Unlike in other lists, a trailing comma is not allowed.
    fn parse_call_args(&mut self) -> ParseResult<Vec<Value>> {
        let mut args = Vec::new();
        if self.try_eat(TokenKind::RParen) {
            return Ok(args);
        }
        loop {
            args.push(self.parse_expr()?);
            if !self.try_eat(TokenKind::Comma) {
                self.expect(TokenKind::RParen)?;
                return Ok(args);
            }
        }
    }

    /// Parses an expression that binds tightest: a literal, name, or anything enclosed by its own tokens.
    fn parse_atom(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        let Some(kind) = self.peek() else {
            return Err(self.unexpected("expression"));
        };
        let loc = self.cur_loc();
        let literal = match kind {
            TokenKind::Ident(_) => return self.parse_def_ref_expr(),
            TokenKind::LParen => return self.parse_paren_expr(),
            TokenKind::LSBracket => return self.parse_array_lit(),
            TokenKind::Cast => {
                self.pos += 1;
                self.expect(TokenKind::LAngle)?;
                let typ = self.parse_type()?;
                self.expect(TokenKind::RAngle)?;
                let input = self.parse_paren_expr()?;
                let loc = self.loc_from(start);
                return Ok(self.region.build_cast(loc, typ, input));
            }
            TokenKind::Sizeof | TokenKind::Alignof => {
                self.pos += 1;
                self.expect(TokenKind::LParen)?;
                let typ = self.parse_type()?;
                self.expect(TokenKind::RParen)?;
                let loc = self.loc_from(start);
                return Ok(if kind == TokenKind::Sizeof {
                    self.region.build_size_of(loc, typ)
                } else {
                    self.region.build_align_of(loc, typ)
                });
            }
            // An integer literal has the first of these types that can represent its value.
            TokenKind::Int(value) => {
                if let Ok(value) = i32::try_from(value) {
                    self.region.build_i32_lit(loc, value)
                } else if let Ok(value) = i64::try_from(value) {
                    self.region.build_i64_lit(loc, value)
                } else {
                    self.region.build_u64_lit(loc, value)
                }
            }
            TokenKind::Float(value) => self.region.build_float_lit(loc, value),
            TokenKind::Char(value) => self.region.build_char_lit(loc, value),
            TokenKind::String(bytes) => self.region.build_string_lit(loc, bytes),
            TokenKind::True => self.region.build_bool_lit(loc, true),
            TokenKind::False => self.region.build_bool_lit(loc, false),
            TokenKind::Null => self.region.build_null_lit(loc),
            _ => return Err(self.unexpected("expression")),
        };
        self.pos += 1;
        Ok(literal)
    }

    /// DefRef | DefRef "{" FieldInits? "}"
    ///
    /// DefRef = ident ("::" ident)*;
    /// FieldInits = FieldInit ("," FieldInit)* ","?;
    /// FieldInit = ident ":" Expr;
    fn parse_def_ref_expr(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        let first = self.expect_ident()?;
        let def_ref = if self.peek() == Some(TokenKind::DColon) {
            let mut segments = vec![first];
            while self.try_eat(TokenKind::DColon) {
                segments.push(self.expect_ident()?);
            }
            let loc = self.loc_from(start);
            self.region.build_path(loc, &segments)
        } else {
            self.region.build_name(self.loc_from(start), first)
        };
        if !self.try_eat(TokenKind::LBrace) {
            return Ok(def_ref);
        }

        let mut inits = Vec::new();
        self.parse_list(TokenKind::RBrace, |p| {
            let init_start = p.pos;
            let name = p.expect_ident()?;
            p.expect(TokenKind::Colon)?;
            let value = p.parse_expr()?;
            let loc = p.loc_from(init_start);
            inits.push(p.region.build_field_init(loc, name, value));
            Ok(())
        })?;
        let loc = self.loc_from(start);
        Ok(self.region.build_struct_lit(loc, def_ref, &inits))
    }

    /// "[" ArrayElems "]" | "[" Expr ";" Expr "]"
    ///
    /// ArrayElems = Expr ("," Expr)* ","?;
    fn parse_array_lit(&mut self) -> ParseResult<Value> {
        let start = self.pos;
        self.expect(TokenKind::LSBracket)?;
        let first = self.parse_expr()?;
        if self.try_eat(TokenKind::Semi) {
            let count = self.parse_expr()?;
            self.expect(TokenKind::RSBracket)?;
            let loc = self.loc_from(start);
            return Ok(self.region.build_array_repeat(loc, first, count));
        }

        let mut elems = vec![first];
        if self.try_eat(TokenKind::Comma) {
            self.parse_list(TokenKind::RSBracket, |p| {
                elems.push(p.parse_expr()?);
                Ok(())
            })?;
        } else {
            self.expect(TokenKind::RSBracket)?;
        }
        let loc = self.loc_from(start);
        Ok(self.region.build_array_lit(loc, &elems))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{OpKind, lexer::Lexer};

    fn parse(source: &str) -> (ParseContext, ParseResult<Def>) {
        let mut ctx = ParseContext {
            strings: StringInterner::new(),
            type_storage: ComplexTypeStorage::new(),
        };
        let file = ctx.strings.get_or_intern("test.dblang");
        let mut lexer = Lexer::new(source, &mut ctx.strings);
        let mut tokens = Vec::new();
        loop {
            let token = lexer.next_token().unwrap();
            if token.kind == TokenKind::Eof {
                break;
            }
            tokens.push(token);
        }
        let def = ctx.parse_def(file, &tokens);
        (ctx, def)
    }

    fn parse_ok(source: &str) -> (ParseContext, Def) {
        let (ctx, def) = parse(source);
        (ctx, def.unwrap_or_else(|e| panic!("{source}: {e}")))
    }

    /// The error, and the source text that it points at.
    fn parse_err(source: &str) -> (String, &str) {
        let Err(e) = parse(source).1 else {
            panic!("expected an error: {source}");
        };
        (e.message, text(source, e.loc))
    }

    fn text(source: &str, loc: Loc) -> &str {
        &source[loc.start as usize..loc.end as usize]
    }

    /// Prints types and ops, the latter as S-expressions.
    struct Printer<'a> {
        ctx: &'a ParseContext,
        region: &'a RegionContext,
    }

    impl Printer<'_> {
        fn name(&self, s: IStr) -> &str {
            self.ctx.strings.get(s)
        }

        fn typ(&self, t: Type) -> String {
            let basic = match t.basic_type {
                BasicType::Named { import, name } => {
                    let import = import.map(|i| format!("{}::", self.name(i)));
                    import.unwrap_or_default() + self.name(name)
                }
                BasicType::Function(f) => {
                    let info = self.ctx.type_storage.func(f);
                    let inputs: Vec<_> = info.inputs.iter().map(|&t| self.typ(t)).collect();
                    let output = info.output.map(|t| format!(" -> {}", self.typ(t)));
                    format!("func({}){}", inputs.join(", "), output.unwrap_or_default())
                }
                primitive => format!("{primitive:?}").to_lowercase(),
            };
            "*".repeat(t.pointer_depth as usize) + &basic
        }

        fn storage(&self, t: &StorageType) -> String {
            match t {
                StorageType::Value(t) => self.typ(t.typ),
                StorageType::Array { elem_type, length } => {
                    format!("[{}; {}]", self.typ(elem_type.typ), self.op(*length))
                }
            }
        }

        fn list(&self, name: &str, ops: impl IntoIterator<Item = Value>) -> String {
            let mut out = format!("({name}");
            for op in ops {
                out += " ";
                out += &self.op(op);
            }
            out + ")"
        }

        fn opt(&self, op: Option<Value>) -> String {
            op.map_or("_".to_string(), |op| self.op(op))
        }

        fn op(&self, value: Value) -> String {
            match self.region.op(value).kind() {
                OpKind::Block(o) => self.list("block", o.stmts().iter()),
                OpKind::Let(o) => {
                    let typ = o.typ().map(|t| format!(": {}", self.typ(t)));
                    format!(
                        "(let {}{} {})",
                        self.name(o.name()),
                        typ.unwrap_or_default(),
                        self.op(o.init())
                    )
                }
                OpKind::Assign(o) => self.list("=", [o.target(), o.value()]),
                OpKind::MulAssign(o) => self.list("*=", [o.target(), o.value()]),
                OpKind::DivAssign(o) => self.list("/=", [o.target(), o.value()]),
                OpKind::RemAssign(o) => self.list("%=", [o.target(), o.value()]),
                OpKind::AddAssign(o) => self.list("+=", [o.target(), o.value()]),
                OpKind::SubAssign(o) => self.list("-=", [o.target(), o.value()]),
                OpKind::ShiftLeftAssign(o) => self.list("<<=", [o.target(), o.value()]),
                OpKind::ShiftRightAssign(o) => self.list(">>=", [o.target(), o.value()]),
                OpKind::BitAndAssign(o) => self.list("&=", [o.target(), o.value()]),
                OpKind::BitXorAssign(o) => self.list("^=", [o.target(), o.value()]),
                OpKind::BitOrAssign(o) => self.list("|=", [o.target(), o.value()]),
                OpKind::Increment(o) => self.list("++", [o.target()]),
                OpKind::Decrement(o) => self.list("--", [o.target()]),
                OpKind::If(o) => {
                    let ops = [o.cond(), o.if_branch()];
                    self.list("if", ops.into_iter().chain(o.else_branch()))
                }
                OpKind::Switch(o) => {
                    self.list("switch", std::iter::once(o.value()).chain(o.cases().iter()))
                }
                OpKind::SwitchCase(o) => {
                    self.list("case", o.labels().iter().chain(std::iter::once(o.body())))
                }
                OpKind::DefaultLabel => "default".to_string(),
                OpKind::While(o) => self.list("while", [o.cond(), o.body()]),
                OpKind::DoWhile(o) => self.list("do", [o.body(), o.cond()]),
                OpKind::For(o) => format!(
                    "(for {} {} {} {})",
                    self.opt(o.init()),
                    self.opt(o.cond()),
                    self.opt(o.step()),
                    self.op(o.body())
                ),
                OpKind::Return(o) => self.list("return", o.val()),
                OpKind::Break => "break".to_string(),
                OpKind::Continue => "continue".to_string(),
                OpKind::Name(o) => self.name(o.name()).to_string(),
                OpKind::Path(o) => {
                    let segments: Vec<_> = o.segments().iter().map(|s| self.name(s)).collect();
                    segments.join("::")
                }
                OpKind::I32Lit(o) => o.value().to_string(),
                OpKind::I64Lit(o) => format!("{}i64", o.value()),
                OpKind::U64Lit(o) => format!("{}u64", o.value()),
                OpKind::FloatLit(o) => format!("{:?}", o.value()),
                OpKind::CharLit(o) => format!("{:?}", o.value() as char),
                OpKind::BoolLit(o) => o.value().to_string(),
                OpKind::StringLit(o) => {
                    format!(
                        "\"{}\"",
                        self.ctx.strings.get_bytes(o.bytes()).escape_ascii()
                    )
                }
                OpKind::NullLit => "null".to_string(),
                OpKind::StructLit(o) => self.list(
                    "struct",
                    std::iter::once(o.struct_name()).chain(o.inits().iter()),
                ),
                OpKind::FieldInit(o) => {
                    format!("{}: {}", self.name(o.name()), self.op(o.value()))
                }
                OpKind::ArrayLit(o) => self.list("array", o.elems().iter()),
                OpKind::ArrayRepeat(o) => self.list("repeat", [o.elem(), o.count()]),
                OpKind::Cast(o) => format!("(cast {} {})", self.typ(o.typ()), self.op(o.input())),
                OpKind::SizeOf(o) => format!("(sizeof {})", self.typ(o.typ())),
                OpKind::AlignOf(o) => format!("(alignof {})", self.typ(o.typ())),
                OpKind::Index(o) => self.list("index", [o.base(), o.index()]),
                OpKind::Call(o) => {
                    self.list("call", std::iter::once(o.callee()).chain(o.args().iter()))
                }
                OpKind::Member(o) => format!("(. {} {})", self.op(o.base()), self.name(o.name())),
                OpKind::PtrMember(o) => {
                    format!("(-> {} {})", self.op(o.base()), self.name(o.name()))
                }
                OpKind::AddrOf(o) => self.list("&", [o.input()]),
                OpKind::Deref(o) => self.list("*", [o.input()]),
                OpKind::Plus(o) => self.list("+", [o.input()]),
                OpKind::Neg(o) => self.list("-", [o.input()]),
                OpKind::BitNot(o) => self.list("~", [o.input()]),
                OpKind::Not(o) => self.list("!", [o.input()]),
                OpKind::Mul(o) => self.list("*", [o.lhs(), o.rhs()]),
                OpKind::Div(o) => self.list("/", [o.lhs(), o.rhs()]),
                OpKind::Rem(o) => self.list("%", [o.lhs(), o.rhs()]),
                OpKind::Add(o) => self.list("+", [o.lhs(), o.rhs()]),
                OpKind::Sub(o) => self.list("-", [o.lhs(), o.rhs()]),
                OpKind::ShiftLeft(o) => self.list("<<", [o.lhs(), o.rhs()]),
                OpKind::ShiftRight(o) => self.list(">>", [o.lhs(), o.rhs()]),
                OpKind::Lt(o) => self.list("<", [o.lhs(), o.rhs()]),
                OpKind::Gt(o) => self.list(">", [o.lhs(), o.rhs()]),
                OpKind::Le(o) => self.list("<=", [o.lhs(), o.rhs()]),
                OpKind::Ge(o) => self.list(">=", [o.lhs(), o.rhs()]),
                OpKind::Eq(o) => self.list("==", [o.lhs(), o.rhs()]),
                OpKind::Ne(o) => self.list("!=", [o.lhs(), o.rhs()]),
                OpKind::BitAnd(o) => self.list("&", [o.lhs(), o.rhs()]),
                OpKind::BitXor(o) => self.list("^", [o.lhs(), o.rhs()]),
                OpKind::BitOr(o) => self.list("|", [o.lhs(), o.rhs()]),
                OpKind::And(o) => self.list("&&", [o.lhs(), o.rhs()]),
                OpKind::Or(o) => self.list("||", [o.lhs(), o.rhs()]),
                OpKind::Conditional(o) => self.list("?", [o.cond(), o.if_true(), o.if_false()]),
            }
        }
    }

    /// Prints a definition without its name.
    fn print(ctx: &ParseContext, def: &Def) -> String {
        let p = Printer {
            ctx,
            region: &def.region,
        };
        match &def.kind {
            DefKind::Struct(s) => {
                let fields = s.fields.iter();
                let fields: Vec<_> = fields
                    .map(|f| format!("{}: {}", p.name(f.name), p.storage(&f.field_type)))
                    .collect();
                format!("struct {{{}}}", fields.join(", "))
            }
            DefKind::Enum(e) => {
                let alts = e.alts.iter().map(|a| match a.value {
                    Some(value) => format!("{} = {}", p.name(a.name), p.op(value)),
                    None => p.name(a.name).to_string(),
                });
                format!("enum {{{}}}", alts.collect::<Vec<_>>().join(", "))
            }
            DefKind::Alias(a) => format!("alias {}", p.typ(a.aliased.typ)),
            DefKind::Func(f) => {
                let params = f.params.iter();
                let params: Vec<_> = params
                    .map(|param| format!("{}: {}", p.name(param.name), p.typ(param.typ)))
                    .collect();
                let output = f.return_type.map(|t| format!(" -> {}", p.typ(t.typ)));
                format!(
                    "func({}){} {}",
                    params.join(", "),
                    output.unwrap_or_default(),
                    p.op(f.body)
                )
            }
            DefKind::Const(c) => format!("const {} {}", p.typ(c.typ.typ), p.op(c.value)),
            DefKind::Global(g) => format!("global {}", p.storage(&g.typ)),
        }
    }

    fn print_def(source: &str) -> String {
        let (ctx, def) = parse_ok(source);
        print(&ctx, &def)
    }

    fn print_expr(expr: &str) -> String {
        let out = print_def(&format!("def X = const: i32 {{ {expr} }}"));
        out.strip_prefix("const i32 ").unwrap().to_string()
    }

    /// Prints the statements in a function body.
    fn print_stmts(stmts: &str) -> String {
        let out = print_def(&format!("def f = func() {{ {stmts} }}"));
        let out = out.strip_prefix("func() (block").unwrap();
        out.strip_suffix(")").unwrap().trim_start().to_string()
    }

    fn stmt_err(stmts: &str) -> String {
        parse_err(&format!("def f = func() {{ {stmts} }}")).0
    }

    #[test]
    fn definitions() {
        for (source, expected) in [
            ("def S = struct {}", "struct {}"),
            (
                "def S = struct { x: i32, next: *S, buf: [c::T; 2 * N], }",
                "struct {x: i32, next: *S, buf: [c::T; (* 2 N)]}",
            ),
            ("def E = enum { A }", "enum {A}"),
            (
                "def E = enum { A, B = 1 << 3, C = f(1, 2), D, }",
                "enum {A, B = (<< 1 3), C = (call f 1 2), D}",
            ),
            ("def A = alias c::T", "alias c::T"),
            ("def f = func() {}", "func() (block)"),
            (
                "def f = func(a: i32, b: **void,) -> *T { return b; }",
                "func(a: i32, b: **void) -> *T (block (return b))",
            ),
            ("def f = func() -> void {}", "func() (block)"),
            ("def C = const: P { P { x: 1 } }", "const P (struct P x: 1)"),
            ("def G = global: *u8", "global *u8"),
            ("def G = global: [f64; 4]", "global [f64; 4]"),
        ] {
            assert_eq!(print_def(source), expected, "{source}");
        }
    }

    #[test]
    fn names_and_locs() {
        let source = " def S :: f = func(a : *T, b: i32) -> *U {} ";
        let (ctx, def) = parse_ok(source);
        assert_eq!(ctx.strings.get(def.source_file), "test.dblang");
        assert_eq!(def.parent.map(|p| ctx.strings.get(p)), Some("S"));
        assert_eq!(ctx.strings.get(def.name), "f");
        assert_eq!(text(source, def.name_loc), "S :: f");
        assert_eq!(text(source, def.loc), source.trim());
        let DefKind::Func(f) = &def.kind else {
            panic!("expected a function");
        };
        let params: Vec<_> = f.params.iter().map(|p| text(source, p.loc)).collect();
        assert_eq!(params, ["a : *T", "b: i32"]);
        assert_eq!(text(source, f.return_type.unwrap().loc), "*U");

        let source = "def E = enum { A, B = (1), }";
        let (_, def) = parse_ok(source);
        assert!(def.parent.is_none());
        assert_eq!(text(source, def.name_loc), "E");
        let DefKind::Enum(e) = &def.kind else {
            panic!("expected an enum");
        };
        let alts: Vec<_> = e.alts.iter().map(|a| text(source, a.loc)).collect();
        assert_eq!(alts, ["A", "B = (1)"]);
    }

    #[test]
    fn types() {
        for typ in [
            "bool", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128",
            "usize", "f32", "f64", "T", "**c::T", "*void",
        ] {
            assert_eq!(
                print_def(&format!("def A = alias {typ}")),
                format!("alias {typ}")
            );
        }
        assert_eq!(
            print_def("def A = alias **func(a: *func() -> void, b: T,) -> *func(x: i8) -> *void"),
            "alias **func(*func(), T) -> *func(i8) -> *void"
        );
    }

    /// Parameter names are not part of a function type.
    #[test]
    fn function_types_are_interned() {
        let (_, def) = parse_ok(
            "def f = func(a: *func(x: i32), b: *func(y: i32) -> void, c: *func(x: i8)) {}",
        );
        let DefKind::Func(f) = def.kind else {
            panic!("expected a function");
        };
        assert_eq!(f.params[0].typ, f.params[1].typ);
        assert_ne!(f.params[0].typ, f.params[2].typ);
    }

    #[test]
    fn atoms() {
        for (source, expected) in [
            ("x", "x"),
            ("a::b::c", "a::b::c"),
            ("2147483647", "2147483647"),
            ("2147483648", "2147483648i64"),
            ("9223372036854775807", "9223372036854775807i64"),
            ("9223372036854775808", "9223372036854775808u64"),
            ("1.5", "1.5"),
            ("'a'", "'a'"),
            (r#""a""#, r#""a\x00""#),
            ("true", "true"),
            ("false", "false"),
            ("null", "null"),
            ("((x))", "x"),
            ("S {}", "(struct S)"),
            (
                "c::S { x: 1, y: T { z: 2, }, }",
                "(struct c::S x: 1 y: (struct T z: 2))",
            ),
            ("[1]", "(array 1)"),
            ("[1, 2]", "(array 1 2)"),
            ("[[1,], [2, 3,]]", "(array (array 1) (array 2 3))"),
            ("[0; N + 1]", "(repeat 0 (+ N 1))"),
            ("cast<*func() -> T>(x + 1)", "(cast *func() -> T (+ x 1))"),
            ("sizeof(*T)", "(sizeof *T)"),
            ("alignof(u8)", "(alignof u8)"),
        ] {
            assert_eq!(print_expr(source), expected, "{source}");
        }
    }

    #[test]
    fn precedence() {
        // From high to low.
        let levels: &[&[&str]] = &[
            &["*", "/", "%"],
            &["+", "-"],
            &["<<", ">>"],
            &["<", ">", "<=", ">="],
            &["==", "!="],
            &["&"],
            &["^"],
            &["|"],
            &["&&"],
            &["||"],
        ];
        for (i, level) in levels.iter().enumerate() {
            for op in *level {
                for same in *level {
                    assert_eq!(
                        print_expr(&format!("a {op} b {same} c")),
                        format!("({same} ({op} a b) c)")
                    );
                }
                for lower in levels[i + 1..].iter().copied().flatten() {
                    assert_eq!(
                        print_expr(&format!("a {op} b {lower} c {op} d")),
                        format!("({lower} ({op} a b) ({op} c d))")
                    );
                    assert_eq!(
                        print_expr(&format!("a {op} (b {lower} c)")),
                        format!("({op} a ({lower} b c))")
                    );
                }
            }
        }

        for (source, expected) in [
            ("a + b * c - d", "(- (+ a (* b c)) d)"),
            ("a || b ? c : d || e", "(? (|| a b) c (|| d e))"),
            ("a ? b : c ? d : e", "(? a b (? c d e))"),
            ("a ? b ? c : d : e", "(? a (? b c d) e)"),
            ("-a * b", "(* (- a) b)"),
            ("a - -b", "(- a (- b))"),
            ("a & &b", "(& a (& b))"),
            ("!~+-*&a", "(! (~ (+ (- (* (& a))))))"),
            ("-a.b", "(- (. a b))"),
            ("(-a).b", "(. (- a) b)"),
            ("*p->x[1]", "(* (index (-> p x) 1))"),
            ("f()(1, a ? b : c).x", "(. (call (call f) 1 (? a b c)) x)"),
            ("S { x: 1 }.x", "(. (struct S x: 1) x)"),
            ("[1, 2][0]", "(index (array 1 2) 0)"),
        ] {
            assert_eq!(print_expr(source), expected, "{source}");
        }
    }

    #[test]
    fn statements() {
        for (source, expected) in [
            ("", ""),
            ("{} { x; }", "(block) (block x)"),
            ("let x = 1; let y: *T = &x;", "(let x 1) (let y: *T (& x))"),
            ("f(); x++; *p--;", "(call f) (++ x) (-- (* p))"),
            ("*p = a ? b : c;", "(= (* p) (? a b c))"),
            ("return; return 1 + 2;", "(return) (return (+ 1 2))"),
            ("break; continue;", "break continue"),
            ("if (a) {}", "(if a (block))"),
            (
                "if (a) { b; } else if (c) {} else { d; }",
                "(if a (block b) (if c (block) (block d)))",
            ),
            ("while (a) { b; }", "(while a (block b))"),
            ("do { a; } while (b);", "(do (block a) b)"),
            ("for (;;) {}", "(for _ _ _ (block))"),
            (
                "for (let i = 0; i < n; i += 2) { f(i); }",
                "(for (let i 0) (< i n) (+= i 2) (block (call f i)))",
            ),
            ("for (f(); ; i++) {}", "(for (call f) _ (++ i) (block))"),
            ("switch (x) {}", "(switch x)"),
            (
                "switch (x) { case 1: case E::A: { a; } default: {} case b ? c : d: {} }",
                "(switch x (case 1 E::A (block a)) (case default (block)) (case (? b c d) (block)))",
            ),
        ] {
            assert_eq!(print_stmts(source), expected, "{source}");
        }
        for op in [
            "=", "*=", "/=", "%=", "+=", "-=", "<<=", ">>=", "&=", "^=", "|=",
        ] {
            assert_eq!(
                print_stmts(&format!("a[0] {op} b + 1;")),
                format!("({op} (index a 0) (+ b 1))")
            );
        }
    }

    /// Every op spans its full source text, including parentheses around its operands but not
    /// around itself.
    #[test]
    fn op_locs() {
        let source = "def f = func() {
            (a) + ((b) * c::d);
            let x : i32 = -(1);
            (g)(x , 2)->y = [ 0 ; 3 ];
            switch (S { z : (4) }) { case 5 : default : { } }
            do { break ; } while (e) ;
            return (6) ;
        }";
        let (_, def) = parse_ok(source);
        let texts: Vec<_> = def
            .region
            .ops()
            .map(|(_, op)| text(source, op.loc()))
            .collect();
        assert_eq!(
            texts,
            [
                "a",
                "b",
                "c::d",
                "(b) * c::d",
                "(a) + ((b) * c::d)",
                "1",
                "-(1)",
                "let x : i32 = -(1)",
                "g",
                "x",
                "2",
                "(g)(x , 2)",
                "(g)(x , 2)->y",
                "0",
                "3",
                "[ 0 ; 3 ]",
                "(g)(x , 2)->y = [ 0 ; 3 ]",
                "S",
                "4",
                "z : (4)",
                "S { z : (4) }",
                "5",
                "default",
                "{ }",
                "case 5 : default : { }",
                "switch (S { z : (4) }) { case 5 : default : { } }",
                "break",
                "{ break ; }",
                "e",
                "do { break ; } while (e)",
                "6",
                "return (6)",
                source.strip_prefix("def f = func() ").unwrap(),
            ]
        );
    }

    #[test]
    fn semantic_errors() {
        for (source, message, at) in [
            (
                "def S = struct { x: i32, y: i32, x: i8 }",
                "duplicate field 'x'",
                "x",
            ),
            (
                "def E = enum { A, A = 1 }",
                "duplicate enum alternative 'A'",
                "A",
            ),
            (
                "def f = func(a: i32, a: i8) {}",
                "duplicate parameter 'a'",
                "a",
            ),
            (
                "def A = alias *func(a: i32, a: i8)",
                "duplicate parameter 'a'",
                "a",
            ),
            (
                "def S::x = const: i32 { 1 }",
                "cannot define 'S::x', because only a function can have a name with '::'",
                "S::x",
            ),
            (
                "def S::T = struct {}",
                "cannot define 'S::T', because only a function can have a name with '::'",
                "S::T",
            ),
        ] {
            assert_eq!(parse_err(source), (message.to_string(), at), "{source}");
        }
        // A nested function type has its own parameters.
        parse_ok("def f = func(a: *func(a: i32), b: *func(a: i32)) {}");
    }

    /// These are left to later passes.
    #[test]
    fn deferred_errors() {
        for stmts in [
            "break;",
            "continue;",
            "1 = 2;",
            "f()++;",
            "switch (x) { default: {} default: {} }",
            "S { x: 1, x: 2 };",
        ] {
            print_stmts(stmts);
        }
        parse_ok("def f = func() -> i32 {}");
        parse_ok("def S = struct { s: S }");
    }

    #[test]
    fn syntax_errors() {
        for (source, message, at) in [
            ("import", "expected DEF, found IMPORT", "import"),
            ("def", "expected IDENT, found end of definition", ""),
            (
                "def a::b::c = func() {}",
                "expected ASSIGN, found DCOLON",
                "::",
            ),
            ("def A = 5", "expected definition kind, found INT", "5"),
            (
                "def A = global: i32 x",
                "unexpected IDENT after end of definition",
                "x",
            ),
            (
                "def A = alias i32 def B = alias i32",
                "unexpected DEF after end of definition",
                "def",
            ),
            (
                "def A = struct { x: i32",
                "expected RBRACE, found end of definition",
                "",
            ),
            ("def A = struct { , }", "expected IDENT, found COMMA", ","),
            (
                "def A = enum {}",
                "enum must have at least one alternative",
                "}",
            ),
            (
                "def A = const: i32 {}",
                "expected expression, found RBRACE",
                "}",
            ),
            (
                "def f = func() -> i32",
                "expected LBRACE, found end of definition",
                "",
            ),
            (
                "def f = func() { {}",
                "expected statement or RBRACE, found end of definition",
                "",
            ),
            ("def A = alias 1", "expected type, found INT", "1"),
            (
                "def A = alias *b::c::T",
                "a type is named by at most an import and a definition",
                "b::c::T",
            ),
        ] {
            assert_eq!(parse_err(source), (message.to_string(), at), "{source}");
        }
    }

    #[test]
    fn invalid_types() {
        for source in [
            "def A = alias void",
            "def A = const: void { 1 }",
            "def A = global: [void; 4]",
            "def f = func(x: void) {}",
            "def f = func() { let x: void = 1; }",
            "def f = func() { cast<void>(1); }",
            "def f = func() { sizeof(void); }",
        ] {
            assert_eq!(
                parse_err(source),
                (
                    "'void' can only be a return type or behind a pointer".to_string(),
                    "void"
                ),
                "{source}"
            );
        }
        for source in [
            "def A = global: func()",
            "def f = func() -> func() {}",
            "def f = func(g: func()) {}",
        ] {
            assert_eq!(
                parse_err(source).0,
                "a function is not a value, use a function pointer '*func(...)'",
                "{source}"
            );
        }
        for source in [
            "def A = global: [[i32; 4]; 4]",
            "def A = global: *[i32; 4]",
            "def A = const: [i32; 1] { [1] }",
            "def f = func(x: [i32; 4]) {}",
            "def f = func() { sizeof([i32; 4]); }",
        ] {
            assert_eq!(
                parse_err(source).0,
                "only a struct field or global can be an array, and arrays cannot be nested",
                "{source}"
            );
        }
    }

    #[test]
    fn invalid_statements() {
        for (stmts, message) in [
            (";", "expected expression, found SEMI"),
            ("x", "expected SEMI, found RBRACE"),
            ("a = b = c;", "expected SEMI, found ASSIGN"),
            ("a[i++] = 0;", "expected RSBRACKET, found DPLUS"),
            ("--x;", "expected expression, found DMINUS"),
            ("a, b;", "expected SEMI, found COMMA"),
            ("f(1,);", "expected expression, found RPAREN"),
            ("[];", "expected expression, found RSBRACKET"),
            ("(S) { x: 1 };", "expected SEMI, found LBRACE"),
            ("x.1;", "expected SEMI, found FLOAT"),
            ("sizeof(1);", "expected type, found INT"),
            ("let x: i32;", "expected ASSIGN, found SEMI"),
            ("if x {}", "expected LPAREN, found IDENT"),
            ("if (x) y;", "expected LBRACE, found IDENT"),
            ("if (x) {} else y;", "expected LBRACE, found IDENT"),
            ("do {} while (x)", "expected SEMI, found RBRACE"),
            ("for (;) {}", "expected expression, found RPAREN"),
            (
                "switch (x) { y; }",
                "expected CASE, DEFAULT or RBRACE, found IDENT",
            ),
            ("switch (x) { case 1: y; }", "expected LBRACE, found IDENT"),
        ] {
            assert_eq!(stmt_err(stmts), message, "{stmts}");
        }
    }
}
