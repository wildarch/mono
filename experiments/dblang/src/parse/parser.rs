use crate::{
    ir::{
        AliasDef, BasicType, Const, ConstDef, Def, DefKind, DefRef, EnumAlt, EnumDef, FuncDef,
        GlobalDef, Loc, Program, RegionContext, SourceFileRef, StorageType, StructDef, StructField,
        Type,
    },
    parse::{
        ParseError, ParseResult,
        lexer::{Token, TokenKind, is_identifier},
    },
};

/// An import in the header of a source file.
#[derive(Clone, Debug)]
pub struct Import {
    /// Path of the imported file, relative to the project root and without extension.
    pub path: String,
    /// Location of the path.
    pub loc: Loc,
}

impl Import {
    /// The name by which the importing file refers to the imported file.
    pub fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }
}

/// Parses the header of a source file, i.e. everything before the first definition.
///
/// Import* where Import = "import" string_lit;
pub fn parse_imports(tokens: &[Token]) -> ParseResult<Vec<Import>> {
    let error = |token: &Token, message: String| ParseError {
        loc: token.loc,
        message,
    };
    let mut imports: Vec<Import> = Vec::new();
    let mut tokens = tokens.iter();
    while let Some(keyword) = tokens.next() {
        if keyword.kind != TokenKind::Import {
            return Err(error(
                keyword,
                format!(
                    "expected {} or a definition, found {}",
                    TokenKind::Import,
                    keyword.kind
                ),
            ));
        }
        let Some(path) = tokens.next() else {
            return Err(error(keyword, "expected import path".to_string()));
        };
        if path.kind != TokenKind::String {
            return Err(error(
                path,
                format!("expected import path, found {}", path.kind),
            ));
        }
        // This also ensures that there is only one way to write the path of a file.
        if !path.body.split('/').all(is_identifier) {
            return Err(error(
                path,
                format!(
                    "invalid import path '{}', it must consist of identifiers separated by '/'",
                    path.body
                ),
            ));
        }
        let import = Import {
            path: path.body.to_string(),
            loc: path.loc,
        };
        if imports.iter().any(|i| i.name() == import.name()) {
            return Err(error(
                path,
                format!("duplicate import with name '{}'", import.name()),
            ));
        }
        imports.push(import);
    }
    Ok(imports)
}

/// Parses a definition at the declaration level.
///
/// This does not parse function bodies, const value expressions or explicit enum values, but otherwise parses definitions fully.
/// It relies on all types being declared before their first use in the source.
/// Types that are used before they are declared are rejected as 'unknown type'.
/// The only exception is that the fields of a struct can refer to the struct itself, but not contain it by value.
///
/// `tokens` are the tokens of a single definition chunk, starting with `def`.
/// The parsed definition is stored in `program`, so that following definitions can refer to it.
/// The imports of the file must already be in `program`, including their declarations.
pub fn parse_decl<'a>(program: &mut Program, tokens: &[Token<'a>]) -> ParseResult<DefRef> {
    let last = tokens
        .last()
        .expect("a definition chunk has at least one token");
    let source_file = last.loc.source_file;
    let mut parser = Parser {
        program,
        source_file,
        tokens,
        pos: 0,
        self_struct: None,
        end_loc: Loc {
            source_file,
            start: last.loc.end,
            end: last.loc.end,
        },
    };
    let def = parser.parse_def()?;
    if let Some(token) = parser.peek() {
        return Err(parser.error_at(
            token,
            format!("unexpected {} after end of definition", token.kind),
        ));
    }
    if def.name.contains("::") && !matches!(def.kind, DefKind::Func(_)) {
        return Err(ParseError {
            loc: tokens[1].loc,
            message: format!(
                "cannot define '{}', because only a function can have a name with '::'",
                def.name
            ),
        });
    }

    let first_name = tokens[1].body;
    if program.lookup_import(source_file, first_name).is_some() {
        let message = if def.name == first_name {
            format!("'{first_name}' is already the name of an import")
        } else {
            format!(
                "cannot define member function '{}', because '{first_name}' is an import",
                def.name
            )
        };
        return Err(ParseError {
            loc: tokens[1].loc,
            message,
        });
    }
    if program.lookup_def(source_file, &def.name).is_some() {
        return Err(ParseError {
            loc: tokens[1].loc,
            message: format!("duplicate definition of '{}'", def.name),
        });
    }
    if let Some(message) = find_member_conflict(program, &def) {
        return Err(ParseError {
            loc: tokens[1].loc,
            message,
        });
    }
    Ok(program.add_def(def))
}

/// Checks the member functions that are affected by adding `def` to `program`.
///
/// A type and its member functions can be defined in any order, so `def` is
/// either a member function or the type that earlier member functions belong to.
/// Returns an error message if a member function is not allowed.
fn find_member_conflict(program: &Program, def: &Def) -> Option<String> {
    if let Some((type_name, func_name)) = def.name.split_once("::") {
        let parent = program.lookup_def(def.source_file, type_name)?;
        return check_member(program.def(parent), func_name);
    }
    program
        .defs()
        .filter(|d| d.source_file == def.source_file && matches!(d.kind, DefKind::Func(_)))
        .filter_map(|d| d.name.split_once("::"))
        .filter(|(type_name, _)| *type_name == def.name)
        .find_map(|(_, func_name)| check_member(def, func_name))
}

/// Returns an error message if `parent` cannot have a member function `func_name`.
fn check_member(parent: &Def, func_name: &str) -> Option<String> {
    let name = format!("{}::{func_name}", parent.name);
    match &parent.kind {
        DefKind::Struct(s) if s.fields.iter().any(|f| f.name == func_name) => {
            Some(format!("'{name}' is both a field and a member function"))
        }
        DefKind::Enum(e) if e.alts.iter().any(|a| a.name == func_name) => Some(format!(
            "'{name}' is both an enum alternative and a member function"
        )),
        DefKind::Alias(_) => Some(format!(
            "cannot define member function '{name}', because '{}' is an alias",
            parent.name
        )),
        DefKind::Func(_) | DefKind::Const(_) | DefKind::Global(_) => Some(format!(
            "cannot define member function '{name}', because '{}' is not a struct or enum",
            parent.name
        )),
        DefKind::Struct(_) | DefKind::Enum(_) => None,
    }
}

/// Parses a definition fully.
///
/// This only handles function definitions, const value expressions and explicit enum values.
/// For other kind of definitions, merely calling `parse_decl` is sufficient.
/// The definition `defref` must have previously been created by `parse_decl`.
pub fn parse_def<'a>(
    program: &mut Program,
    tokens: &[Token<'a>],
    defref: DefRef,
) -> ParseResult<()> {
    unimplemented!()
}

/// A path that names a definition, with the import (if any) resolved.
struct DefPath {
    /// The path as written in the source.
    text: String,
    loc: Loc,
    /// The file that should contain the definition.
    source_file: SourceFileRef,
    /// The path without the import.
    name: String,
}

/// Recursive descent parser over the tokens of one definition.
struct Parser<'p, 't, 'a> {
    program: &'p Program,
    /// The file that contains the tokens.
    source_file: SourceFileRef,
    tokens: &'t [Token<'a>],
    pos: usize,
    /// The name and future reference of the struct that is being parsed.
    /// It is not in `program` yet, but its fields can refer to it.
    self_struct: Option<(String, DefRef)>,
    /// Location used for errors at the end of the tokens.
    end_loc: Loc,
}

impl<'p, 't, 'a> Parser<'p, 't, 'a> {
    fn peek(&self) -> Option<&'t Token<'a>> {
        self.tokens.get(self.pos)
    }

    fn peek_kind(&self) -> Option<TokenKind> {
        self.peek().map(|t| t.kind)
    }

    fn error_at(&self, token: &Token<'a>, message: impl Into<String>) -> ParseError {
        ParseError {
            loc: token.loc,
            message: message.into(),
        }
    }

    /// Error at the current token (or the end of the definition).
    fn error_here(&self, message: impl Into<String>) -> ParseError {
        ParseError {
            loc: self.peek().map_or(self.end_loc, |t| t.loc),
            message: message.into(),
        }
    }

    fn unexpected(&self, expected: &str) -> ParseError {
        match self.peek() {
            Some(token) => {
                self.error_at(token, format!("expected {expected}, found {}", token.kind))
            }
            None => self.error_here(format!("expected {expected}, found end of definition")),
        }
    }

    /// Consumes the next token if it has kind `kind`.
    fn try_eat(&mut self, kind: TokenKind) -> Option<&'t Token<'a>> {
        let token = self.peek().filter(|t| t.kind == kind)?;
        self.pos += 1;
        Some(token)
    }

    /// Consumes the next token, which must have kind `kind`.
    fn expect(&mut self, kind: TokenKind) -> ParseResult<&'t Token<'a>> {
        self.try_eat(kind)
            .ok_or_else(|| self.unexpected(&format!("{kind}")))
    }

    fn expect_ident(&mut self) -> ParseResult<&'a str> {
        Ok(self.expect(TokenKind::Ident)?.body)
    }

    /// Parses a comma-separated list of items up to and including `close`. A
    /// trailing comma is allowed.
    fn parse_list(
        &mut self,
        close: TokenKind,
        mut item: impl FnMut(&mut Self) -> ParseResult<()>,
    ) -> ParseResult<()> {
        loop {
            if self.try_eat(close).is_some() {
                return Ok(());
            }
            item(self)?;
            if self.try_eat(TokenKind::Comma).is_none() {
                self.expect(close)?;
                return Ok(());
            }
        }
    }

    /// Def = "def" (ident "::")? ident "=" AnyDef;
    fn parse_def(&mut self) -> ParseResult<Def> {
        self.expect(TokenKind::Def)?;
        let mut name = self.expect_ident()?.to_string();
        if self.try_eat(TokenKind::DColon).is_some() {
            name += "::";
            name += self.expect_ident()?;
        }
        self.expect(TokenKind::Assign)?;

        let kind = match self.peek_kind() {
            Some(TokenKind::Struct) => {
                self.self_struct = Some((name.clone(), self.program.next_def_ref()));
                self.parse_struct()?
            }
            Some(TokenKind::Enum) => self.parse_enum()?,
            Some(TokenKind::Alias) => self.parse_alias()?,
            Some(TokenKind::Func) => self.parse_func()?,
            Some(TokenKind::Const) => self.parse_const()?,
            Some(TokenKind::Global) => self.parse_global()?,
            _ => return Err(self.unexpected("definition kind")),
        };
        Ok(Def {
            name,
            source_file: self.source_file,
            kind,
        })
    }

    /// StructDef = "struct" "{" StructFields? "}";
    ///
    /// Fields can refer to the struct itself, e.g. `next: *Node` inside `Node`,
    /// but cannot contain it by value.
    fn parse_struct(&mut self) -> ParseResult<DefKind> {
        self.expect(TokenKind::Struct)?;
        self.expect(TokenKind::LBrace)?;
        let mut fields: Vec<StructField> = Vec::new();
        self.parse_list(TokenKind::RBrace, |p| {
            let name_token = p.expect(TokenKind::Ident)?;
            p.expect(TokenKind::Colon)?;
            let type_pos = p.pos;
            let field_type = p.parse_storage_type()?;
            p.check_not_self(&field_type, type_pos)?;
            if fields.iter().any(|f| f.name == name_token.body) {
                return Err(
                    p.error_at(name_token, format!("duplicate field '{}'", name_token.body))
                );
            }
            fields.push(StructField {
                name: name_token.body.to_string(),
                field_type,
            });
            Ok(())
        })?;
        Ok(DefKind::Struct(StructDef { fields }))
    }

    /// Returns an error if a field of type `field_type` contains the current struct by value.
    /// `type_pos` is the position of the first token of the type.
    fn check_not_self(&self, field_type: &StorageType, type_pos: usize) -> ParseResult<()> {
        let (StorageType::Value(typ) | StorageType::Array { elem_type: typ, .. }) = field_type;
        match &self.self_struct {
            Some((name, self_ref)) if *typ == Type::for_struct(*self_ref) => Err(self.error_at(
                &self.tokens[type_pos],
                format!("struct '{name}' cannot contain itself, use a pointer '*{name}'"),
            )),
            _ => Ok(()),
        }
    }

    /// EnumDef = "enum" "{" EnumAlt ("," EnumAlt)* ","? "}";
    /// EnumAlt = ident ("=" Expr)?;
    ///
    /// Explicit values are skipped, they are parsed after all declarations.
    /// Alternatives from the first explicit value onwards have no value until then.
    fn parse_enum(&mut self) -> ParseResult<DefKind> {
        self.expect(TokenKind::Enum)?;
        self.expect(TokenKind::LBrace)?;
        let mut alts: Vec<EnumAlt> = Vec::new();
        let mut has_explicit = false;
        self.parse_list(TokenKind::RBrace, |p| {
            let name_token = p.expect(TokenKind::Ident)?;
            if alts.iter().any(|a| a.name == name_token.body) {
                return Err(p.error_at(
                    name_token,
                    format!("duplicate enum alternative '{}'", name_token.body),
                ));
            }
            if p.try_eat(TokenKind::Assign).is_some() {
                p.skip_expr()?;
                has_explicit = true;
            }
            let value = (!has_explicit).then(|| Const::U32(alts.len() as u32));
            alts.push(EnumAlt {
                name: name_token.body.to_string(),
                value,
            });
            Ok(())
        })?;
        if alts.is_empty() {
            return Err(self.error_at(
                &self.tokens[self.pos - 1],
                "enum must have at least one alternative",
            ));
        }
        Ok(DefKind::Enum(EnumDef { alts }))
    }

    /// AliasDef = "alias" Type;
    fn parse_alias(&mut self) -> ParseResult<DefKind> {
        self.expect(TokenKind::Alias)?;
        let aliased = self.parse_type()?;
        Ok(DefKind::Alias(AliasDef { aliased }))
    }

    /// FuncDef = "func" "(" FuncParams? ")" ("->" ReturnType)? Block;
    ///
    /// The body is skipped, it is parsed after all declarations.
    fn parse_func(&mut self) -> ParseResult<DefKind> {
        let (param_types, return_type) = self.parse_func_signature()?;
        if self.peek_kind() != Some(TokenKind::LBrace) {
            return Err(self.unexpected("function body"));
        }
        self.skip_balanced()?;

        let mut region = RegionContext::new();
        let entry_block = region.add_block();
        Ok(DefKind::Func(FuncDef {
            param_types,
            return_type,
            region,
            entry_block,
        }))
    }

    /// "func" "(" FuncParams? ")" ("->" Type)?
    fn parse_func_signature(&mut self) -> ParseResult<(Vec<Type>, Type)> {
        self.expect(TokenKind::Func)?;
        self.expect(TokenKind::LParen)?;
        let mut param_names: Vec<&'a str> = Vec::new();
        let mut param_types = Vec::new();
        self.parse_list(TokenKind::RParen, |p| {
            let name_token = p.expect(TokenKind::Ident)?;
            if param_names.contains(&name_token.body) {
                return Err(p.error_at(
                    name_token,
                    format!("duplicate parameter '{}'", name_token.body),
                ));
            }
            param_names.push(name_token.body);
            p.expect(TokenKind::Colon)?;
            param_types.push(p.parse_type()?);
            Ok(())
        })?;
        let return_type = if self.try_eat(TokenKind::Arrow).is_some() {
            self.parse_type_or_void()?
        } else {
            Type::void()
        };
        Ok((param_types, return_type))
    }

    /// ConstDef = "const" ":" Type "{" Expr "}";
    ///
    /// The value expression is skipped, it is parsed after all declarations.
    fn parse_const(&mut self) -> ParseResult<DefKind> {
        self.expect(TokenKind::Const)?;
        self.expect(TokenKind::Colon)?;
        let typ = self.parse_type()?;
        if self.peek_kind() != Some(TokenKind::LBrace) {
            return Err(self.unexpected(&format!("{}", TokenKind::LBrace)));
        }
        let open_pos = self.pos;
        self.skip_balanced()?;
        if self.pos == open_pos + 2 {
            // Only "{" "}".
            return Err(self.error_at(&self.tokens[open_pos + 1], "expected expression"));
        }
        Ok(DefKind::Const(ConstDef {
            typ,
            region: RegionContext::new(),
            value: None,
        }))
    }

    /// GlobalDef = "global" ":" StorageType;
    fn parse_global(&mut self) -> ParseResult<DefKind> {
        self.expect(TokenKind::Global)?;
        self.expect(TokenKind::Colon)?;
        let typ = self.parse_storage_type()?;
        Ok(DefKind::Global(GlobalDef { typ }))
    }

    /// StorageType = Type | StorageArray;
    /// StorageArray = "[" Type ";" Expr "]";
    ///
    /// Only for struct fields and globals, arrays are not allowed anywhere else.
    fn parse_storage_type(&mut self) -> ParseResult<StorageType> {
        if self.try_eat(TokenKind::LSBracket).is_none() {
            return Ok(StorageType::Value(self.parse_type()?));
        }
        let elem_type = self.parse_type()?;
        self.expect(TokenKind::Semi)?;
        let length = self.parse_array_length()?;
        self.expect(TokenKind::RSBracket)?;
        Ok(StorageType::Array { elem_type, length })
    }

    /// ReturnType = Type | "void";
    ///
    /// Only for return types and pointees, `void` is not allowed anywhere else.
    fn parse_type_or_void(&mut self) -> ParseResult<Type> {
        if self.try_eat(TokenKind::Void).is_some() {
            return Ok(Type::void());
        }
        self.parse_type()
    }

    /// Type = TypePrimitive | TypeDef | TypePointer;
    fn parse_type(&mut self) -> ParseResult<Type> {
        let primitive = match self.peek_kind() {
            Some(TokenKind::Bool) => Some(BasicType::Bool),
            Some(TokenKind::I8) => Some(BasicType::I8),
            Some(TokenKind::I16) => Some(BasicType::I16),
            Some(TokenKind::I32) => Some(BasicType::I32),
            Some(TokenKind::I64) => Some(BasicType::I64),
            Some(TokenKind::I128) => Some(BasicType::I128),
            Some(TokenKind::Isize) => Some(BasicType::Isize),
            Some(TokenKind::U8) => Some(BasicType::U8),
            Some(TokenKind::U16) => Some(BasicType::U16),
            Some(TokenKind::U32) => Some(BasicType::U32),
            Some(TokenKind::U64) => Some(BasicType::U64),
            Some(TokenKind::U128) => Some(BasicType::U128),
            Some(TokenKind::Usize) => Some(BasicType::Usize),
            Some(TokenKind::F32) => Some(BasicType::F32),
            Some(TokenKind::F64) => Some(BasicType::F64),
            _ => None,
        };
        if let Some(basic_type) = primitive {
            self.pos += 1;
            return Ok(Type::basic(basic_type));
        }

        match self.peek_kind() {
            Some(TokenKind::Ident) => self.parse_def_ref_type(),
            Some(TokenKind::Asterisk) => {
                // TypePointer = "*" (Type | TypeFunction | "void");
                self.pos += 1;
                let mut pointee = if self.peek_kind() == Some(TokenKind::Func) {
                    let (inputs, output) = self.parse_func_signature()?;
                    Type::for_function(inputs, output)
                } else {
                    self.parse_type_or_void()?
                };
                pointee.pointer_depth += 1;
                Ok(pointee)
            }
            Some(TokenKind::LSBracket) => Err(self.error_at(
                &self.tokens[self.pos],
                "only a struct field or global can be an array, and arrays cannot be nested",
            )),
            Some(TokenKind::Func) => Err(self.error_at(
                &self.tokens[self.pos],
                "a function is not a value, use a function pointer '*func(...)'",
            )),
            Some(TokenKind::Void) => Err(self.error_at(
                &self.tokens[self.pos],
                "'void' can only be a return type or behind a pointer",
            )),
            _ => Err(self.unexpected("type")),
        }
    }

    /// The length of an array field or global.
    ///
    /// Only integer literals are supported, because const expressions are not
    /// parsed at the declaration level.
    ///
    /// TODO: support const expressions as array lengths (e.g. `[u8; N]` or
    /// `[u8; 2 * N]`).
    fn parse_array_length(&mut self) -> ParseResult<usize> {
        let token = self.peek().ok_or_else(|| self.unexpected("array length"))?;
        if token.kind != TokenKind::Int {
            return Err(self.error_at(token, "array length must be an integer literal"));
        }
        self.pos += 1;

        let digits: String = token.body.chars().filter(|&c| c != '_').collect();
        let (radix, digits) = if let Some(d) = digits
            .strip_prefix("0x")
            .or_else(|| digits.strip_prefix("0X"))
        {
            (16, d)
        } else if let Some(d) = digits
            .strip_prefix("0b")
            .or_else(|| digits.strip_prefix("0B"))
        {
            (2, d)
        } else {
            (10, digits.as_str())
        };
        let length = usize::from_str_radix(digits, radix)
            .map_err(|_| self.error_at(token, "array length is too large"))?;
        if length == 0 {
            return Err(self.error_at(token, "array length must be at least 1"));
        }
        Ok(length)
    }

    /// DefRef = ident ("::" ident)*;
    ///
    /// Only determines which file the path refers to, the definition may not exist.
    fn parse_def_path(&mut self) -> ParseResult<DefPath> {
        let first = self.expect(TokenKind::Ident)?;
        let mut last = first;
        let mut rest: Vec<&'a str> = Vec::new();
        while self.try_eat(TokenKind::DColon).is_some() {
            last = self.expect(TokenKind::Ident)?;
            rest.push(last.body);
        }

        let mut parts = vec![first.body];
        parts.extend(&rest);
        let text = parts.join("::");
        // An import by itself is not a definition, so it is only resolved in front of a '::'.
        let import = self
            .program
            .lookup_import(self.source_file, first.body)
            .filter(|_| !rest.is_empty());
        let (source_file, name) = match import {
            Some(imported) => (imported, rest.join("::")),
            None => (self.source_file, text.clone()),
        };
        Ok(DefPath {
            text,
            loc: Loc {
                source_file: self.source_file,
                start: first.loc.start,
                end: last.loc.end,
            },
            source_file,
            name,
        })
    }

    /// TypeDef = DefRef;
    ///
    /// Resolves the definition, which must be a type that is already declared,
    /// or the struct that is being parsed.
    fn parse_def_ref_type(&mut self) -> ParseResult<Type> {
        let path = self.parse_def_path()?;
        if let Some((name, self_ref)) = &self.self_struct
            && path.source_file == self.source_file
            && path.name == *name
        {
            return Ok(Type::for_struct(*self_ref));
        }
        let Some(def_ref) = self.program.lookup_def(path.source_file, &path.name) else {
            return Err(ParseError {
                loc: path.loc,
                message: format!("unknown type '{}'", path.text),
            });
        };
        match &self.program.def(def_ref).kind {
            DefKind::Struct(_) => Ok(Type::for_struct(def_ref)),
            DefKind::Enum(_) => Ok(Type::for_enum(def_ref)),
            DefKind::Alias(alias) => Ok(alias.aliased.clone()),
            DefKind::Func(_) | DefKind::Const(_) | DefKind::Global(_) => Err(ParseError {
                loc: path.loc,
                message: format!("'{}' is not a type", path.text),
            }),
        }
    }

    /// Skips an expression, up to but excluding the first ',', or closing
    /// bracket that is not nested inside the expression.
    fn skip_expr(&mut self) -> ParseResult<()> {
        let start = self.pos;
        while let Some(kind) = self.peek_kind() {
            match kind {
                TokenKind::Comma | TokenKind::RParen | TokenKind::RBrace | TokenKind::RSBracket => {
                    break;
                }
                TokenKind::LParen | TokenKind::LBrace | TokenKind::LSBracket => {
                    self.skip_balanced()?
                }
                _ => self.pos += 1,
            }
        }
        if self.pos == start {
            return Err(self.unexpected("expression"));
        }
        Ok(())
    }

    /// Skips an opening bracket at the current position, and everything up to
    /// and including the matching closing bracket.
    fn skip_balanced(&mut self) -> ParseResult<()> {
        let mut stack: Vec<&'t Token<'a>> = Vec::new();
        loop {
            let Some(token) = self.peek() else {
                let open = stack.last().expect("skip_balanced starts at a bracket");
                return Err(self.error_at(open, format!("unclosed {}", open.kind)));
            };
            self.pos += 1;
            match token.kind {
                TokenKind::LParen | TokenKind::LBrace | TokenKind::LSBracket => stack.push(token),
                TokenKind::RParen | TokenKind::RBrace | TokenKind::RSBracket => {
                    let Some(open) = stack.pop() else {
                        return Err(self.error_at(token, format!("unexpected {}", token.kind)));
                    };
                    let expected = match open.kind {
                        TokenKind::LParen => TokenKind::RParen,
                        TokenKind::LBrace => TokenKind::RBrace,
                        _ => TokenKind::RSBracket,
                    };
                    if token.kind != expected {
                        return Err(self.error_at(
                            token,
                            format!(
                                "expected {expected} to close {}, found {}",
                                open.kind, token.kind
                            ),
                        ));
                    }
                    if stack.is_empty() {
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;
    use crate::ir::InFilePos;
    use crate::parse::lexer::lex;

    /// Parses each source in order, one definition per source.
    fn parse_all(sources: &[&str]) -> (Program, Vec<ParseResult<DefRef>>) {
        let mut program = Program::new();
        let file = program.add_source_file("test.db");
        let mut results = Vec::new();
        for source in sources {
            let mut tokens = Vec::new();
            lex(source, file, InFilePos::start_of_file(), &mut tokens).unwrap();
            results.push(parse_decl(&mut program, &tokens));
        }
        (program, results)
    }

    fn parse_ok(sources: &[&str]) -> (Program, Vec<DefRef>) {
        let (program, results) = parse_all(sources);
        let defs = results.into_iter().map(|r| r.unwrap()).collect();
        (program, defs)
    }

    fn parse_err(sources: &[&str]) -> String {
        let (_, mut results) = parse_all(sources);
        let last = results.pop().unwrap();
        for r in results {
            r.unwrap();
        }
        last.unwrap_err().message
    }

    #[test]
    fn struct_def() {
        let (program, defs) = parse_ok(&[
            "def Inner = struct {}",
            "def Point = struct { x: i32, y: *Inner, z: [u8; 0x1_0], }",
        ]);
        let def = program.def(defs[1]);
        assert_eq!(def.name, "Point");
        let DefKind::Struct(s) = &def.kind else {
            panic!("expected struct");
        };
        let names: Vec<_> = s.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, ["x", "y", "z"]);
        assert_eq!(
            s.fields[0].field_type,
            StorageType::Value(Type::basic(BasicType::I32))
        );
        assert_eq!(
            s.fields[1].field_type,
            StorageType::Value(Type {
                basic_type: BasicType::Struct(defs[0]),
                pointer_depth: 1,
            })
        );
        assert_eq!(
            s.fields[2].field_type,
            StorageType::Array {
                elem_type: Type::basic(BasicType::U8),
                length: 16,
            }
        );
    }

    #[test]
    fn self_referencing_struct() {
        let (program, defs) = parse_ok(&[
            "def Other = struct {}",
            "def Node = struct { a: *Node, b: **Node, c: [*Node; 2], d: *func(n: *Node) -> *Node, e: *func(n: Node) -> Node }",
            "def List = struct { head: *Node }",
        ]);
        let node = Type::for_struct(defs[1]);
        let ptr = |depth| Type {
            pointer_depth: depth,
            ..node.clone()
        };
        let func_ptr = |t: Type| Type {
            pointer_depth: 1,
            ..Type::for_function(vec![t.clone()], t)
        };
        let field_types = |def| match &program.def(def).kind {
            DefKind::Struct(s) => s
                .fields
                .iter()
                .map(|f| f.field_type.clone())
                .collect::<Vec<_>>(),
            _ => panic!("expected struct"),
        };
        assert_eq!(
            field_types(defs[1]),
            [
                StorageType::Value(ptr(1)),
                StorageType::Value(ptr(2)),
                StorageType::Array {
                    elem_type: ptr(1),
                    length: 2
                },
                StorageType::Value(func_ptr(ptr(1))),
                StorageType::Value(func_ptr(ptr(0))),
            ]
        );
        assert_eq!(field_types(defs[2]), [StorageType::Value(ptr(1))]);
    }

    #[test]
    fn invalid_self_references() {
        for source in [
            "def S = struct { s: S }",
            "def S = struct { p: *S, s: [S; 2] }",
        ] {
            assert_eq!(
                parse_err(&[source]),
                "struct 'S' cannot contain itself, use a pointer '*S'"
            );
        }
        // Only structs can refer to themselves, and only to themselves.
        assert_eq!(parse_err(&["def L = alias *L"]), "unknown type 'L'");
        assert_eq!(parse_err(&["def A = struct { b: *B }"]), "unknown type 'B'");
        assert_eq!(
            parse_err(&["def S = struct {}", "def S = struct { s: *S }"]),
            "duplicate definition of 'S'"
        );
    }

    #[test]
    fn enum_def() {
        let (program, defs) = parse_ok(&[
            "def Color = enum { RED, GREEN, BLUE = (1 + 2) * 3, PINK, GRAY = f(1, 2), }",
        ]);
        let DefKind::Enum(e) = &program.def(defs[0]).kind else {
            panic!("expected enum");
        };
        let names: Vec<_> = e.alts.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(names, ["RED", "GREEN", "BLUE", "PINK", "GRAY"]);
        assert_matches!(e.alts[0].value, Some(Const::U32(0)));
        assert_matches!(e.alts[1].value, Some(Const::U32(1)));
        // Unknown until the explicit values are parsed.
        assert!(e.alts[2..].iter().all(|a| a.value.is_none()));
    }

    #[test]
    fn alias_def() {
        let (program, defs) = parse_ok(&[
            "def Color = enum { RED }",
            "def C = alias Color",
            "def D = alias C",
        ]);
        let DefKind::Alias(a) = &program.def(defs[2]).kind else {
            panic!("expected alias");
        };
        assert_matches!(a.aliased.basic_type, BasicType::Enum(_));
    }

    #[test]
    fn alias_of_primitive_and_pointer() {
        let (program, defs) = parse_ok(&[
            "def Size = alias u64",
            "def Point = struct { x: i32 }",
            "def P = alias *Point",
            "def PP = alias *P",
            "def Cb = alias *func(x: i32) -> bool",
        ]);
        let aliased = |i: usize| {
            let DefKind::Alias(a) = &program.def(defs[i]).kind else {
                panic!("expected alias");
            };
            a.aliased.clone()
        };
        assert_eq!(aliased(0), Type::basic(BasicType::U64));
        assert_eq!(
            aliased(3),
            Type {
                basic_type: BasicType::Struct(defs[1]),
                pointer_depth: 2,
            }
        );
        assert_matches!(aliased(4).basic_type, BasicType::Function(_));
        assert_eq!(aliased(4).pointer_depth, 1);
    }

    #[test]
    fn func_def() {
        let (program, defs) = parse_ok(&[
            "def Point = struct { x: i32 }",
            "def Point::len = func(p: *Point, f: *func(a: i32) -> bool,) -> i64 {\n  if (x) { return {}; }\n}",
            "def main = func() {}",
        ]);
        let def = program.def(defs[1]);
        assert_eq!(def.name, "Point::len");
        let DefKind::Func(f) = &def.kind else {
            panic!("expected func");
        };
        assert_eq!(f.param_types.len(), 2);
        assert_matches!(f.param_types[1].basic_type, BasicType::Function(_));
        assert_eq!(f.param_types[1].pointer_depth, 1);
        assert_matches!(f.return_type.basic_type, BasicType::I64);

        let DefKind::Func(f) = &program.def(defs[2]).kind else {
            panic!("expected func");
        };
        assert!(f.param_types.is_empty());
        assert_matches!(f.return_type.basic_type, BasicType::Void);
    }

    #[test]
    fn void_types() {
        let (program, defs) = parse_ok(&[
            "def f = func(p: *void, g: *func() -> void) -> void {}",
            "def G = global: [**void; 2]",
        ]);
        let DefKind::Func(f) = &program.def(defs[0]).kind else {
            panic!("expected func");
        };
        assert_matches!(f.param_types[0].basic_type, BasicType::Void);
        assert_eq!(f.param_types[0].pointer_depth, 1);
        assert_eq!(f.return_type, Type::void());
        let DefKind::Global(g) = &program.def(defs[1]).kind else {
            panic!("expected global");
        };
        assert_eq!(
            g.typ,
            StorageType::Array {
                elem_type: Type {
                    basic_type: BasicType::Void,
                    pointer_depth: 2,
                },
                length: 2,
            }
        );

        for source in [
            "def A = global: void",
            "def A = const: void { 1 }",
            "def A = struct { x: void }",
            "def A = global: [void; 4]",
            "def f = func(x: void) {}",
            "def f = func(g: *func(x: void)) {}",
        ] {
            assert_eq!(
                parse_err(&[source]),
                "'void' can only be a return type or behind a pointer"
            );
        }
    }

    #[test]
    fn float_types() {
        let (program, defs) = parse_ok(&["def G = global: f32", "def H = global: *f64"]);
        let DefKind::Global(g) = &program.def(defs[0]).kind else {
            panic!("expected global");
        };
        assert_eq!(g.typ, StorageType::Value(Type::basic(BasicType::F32)));
        let DefKind::Global(h) = &program.def(defs[1]).kind else {
            panic!("expected global");
        };
        assert_eq!(
            h.typ,
            StorageType::Value(Type {
                basic_type: BasicType::F64,
                pointer_depth: 1,
            })
        );
    }

    #[test]
    fn const_and_global_def() {
        let (program, defs) = parse_ok(&["def N = const: u32 { 1 + 2 }", "def G = global: **u8"]);
        let DefKind::Const(c) = &program.def(defs[0]).kind else {
            panic!("expected const");
        };
        assert_matches!(c.typ.basic_type, BasicType::U32);
        assert!(c.value.is_none());
        let DefKind::Global(g) = &program.def(defs[1]).kind else {
            panic!("expected global");
        };
        assert_eq!(
            g.typ,
            StorageType::Value(Type {
                basic_type: BasicType::U8,
                pointer_depth: 2,
            })
        );
    }

    #[test]
    fn arrays_are_storage_only() {
        for source in [
            "def A = global: [[i32; 4]; 4]",
            "def A = global: *[i32; 4]",
            "def A = struct { x: [[i32; 4]; 4] }",
            "def A = struct { x: *[i32; 4] }",
            "def A = const: [i32; 1] { [1] }",
            "def f = func(x: [i32; 4]) {}",
            "def f = func() -> [i32; 4] {}",
            "def f = func(g: *func(x: [i32; 4])) {}",
        ] {
            assert_eq!(
                parse_err(&[source]),
                "only a struct field or global can be an array, and arrays cannot be nested",
                "{source}"
            );
        }
    }

    #[test]
    fn errors() {
        assert_eq!(parse_err(&["def A = struct { b: B }"]), "unknown type 'B'");
        assert_eq!(
            parse_err(&["def f = func() {}", "def A = global: f"]),
            "'f' is not a type"
        );
        for source in [
            "def A = global: func()",
            "def A = global: [func(); 2]",
            "def f = func() -> func() {}",
        ] {
            assert_eq!(
                parse_err(&[source]),
                "a function is not a value, use a function pointer '*func(...)'"
            );
        }
        assert_eq!(
            parse_err(&["def A = struct {}", "def A = struct {}"]),
            "duplicate definition of 'A'"
        );
        assert_eq!(
            parse_err(&["def A = struct { x: i32, x: i32 }"]),
            "duplicate field 'x'"
        );
        for sources in [
            ["def A = struct { x: i32 }", "def A::x = func() {}"],
            ["def A::x = func() {}", "def A = struct { x: i32 }"],
        ] {
            assert_eq!(
                parse_err(&sources),
                "'A::x' is both a field and a member function"
            );
        }
        for sources in [
            ["def E = enum { A, B }", "def E::B = func() {}"],
            ["def E::B = func() {}", "def E = enum { A, B }"],
        ] {
            assert_eq!(
                parse_err(&sources),
                "'E::B' is both an enum alternative and a member function"
            );
        }
        for sources in [
            [
                "def A = struct {}",
                "def P = alias A",
                "def P::f = func() {}",
            ],
            [
                "def A = struct {}",
                "def P::f = func() {}",
                "def P = alias A",
            ],
        ] {
            assert_eq!(
                parse_err(&sources),
                "cannot define member function 'P::f', because 'P' is an alias"
            );
        }
        for sources in [
            ["def f = func() {}", "def f::g = func() {}"],
            ["def f::g = func() {}", "def f = func() {}"],
        ] {
            assert_eq!(
                parse_err(&sources),
                "cannot define member function 'f::g', because 'f' is not a struct or enum"
            );
        }
        assert_eq!(
            parse_err(&["def C = const: i32 { 1 }", "def C::g = func() {}"]),
            "cannot define member function 'C::g', because 'C' is not a struct or enum"
        );
        for source in ["def A::x = const: i32 { 1 }", "def A::T = struct {}"] {
            assert!(
                parse_err(&[source]).ends_with("because only a function can have a name with '::'")
            );
        }
        assert_eq!(
            parse_err(&["def A = global: i32 x"]),
            "unexpected IDENT after end of definition"
        );
        assert_eq!(
            parse_err(&["def A = struct { x: i32"]),
            "expected RBRACE, found end of definition"
        );
        assert_eq!(
            parse_err(&["def f = func() { ( }"]),
            "expected RPAREN to close LPAREN, found RBRACE"
        );
        assert_eq!(parse_err(&["def f = func() { {}"]), "unclosed LBRACE");
        assert_eq!(
            parse_err(&["def A = enum {}"]),
            "enum must have at least one alternative"
        );
        assert_eq!(parse_err(&["def A = const: i32 {}"]), "expected expression");
        assert_eq!(
            parse_err(&["def A = global: [i32; N]"]),
            "array length must be an integer literal"
        );
        for source in [
            "def A = global: [i32; 0]",
            "def A = struct { x: [i32; 0x0] }",
        ] {
            assert_eq!(parse_err(&[source]), "array length must be at least 1");
        }
        assert_eq!(
            parse_err(&["def A = 5"]),
            "expected definition kind, found INT"
        );
    }
}
