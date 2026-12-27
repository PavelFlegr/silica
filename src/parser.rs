//! Lexer, recursive-descent parser, and IR lowerer for Silica (`.slc`).
//!
//! Compiles human- and LLM-friendly Silica kernel source directly into
//! [`crate::ir::Module`] with compile-time `unroll` expansion, constant
//! folding, x86-64 addressing-mode folding, bottom-tested loops, and static
//! `ReadOnly` region enforcement.

use std::collections::{HashMap, HashSet};

use crate::ir::{
    BasicBlock, BlockId, CmpOp, Inst, Kernel, Module, Param, PrefetchLevel, RegBudget,
    RegionAccess, ResolvedUnroll, TargetProfile, Terminator, Type, VReg,
};

/// Parses a Silica source module into typed, lowered Silica IR.
pub fn parse_module(src: &str) -> Result<Module, String> {
    let tokens = Lexer::new(src).tokenize()?;
    let ast_kernels = Parser::new(tokens).parse_module()?;
    let mut kernels = Vec::new();
    let mut specs = Vec::new();
    for ast_k in ast_kernels {
        let is_spec = ast_k.is_spec;
        let lowered = lower_kernel(ast_k)?;
        if is_spec {
            specs.push(lowered);
        } else {
            kernels.push(lowered);
        }
    }
    Ok(Module { kernels, specs })
}

// ============================================================================
// Lexer
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Span {
    line: usize,
    col: usize,
}

impl std::fmt::Display for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    // Identifiers & literals
    Ident(String),
    Int(i64),
    Float(f32),

    // Keywords
    Kernel,
    Spec,
    Const,
    Let,
    Var,
    Unroll,
    In,
    Loop,
    Step,
    Branch,
    Else,
    Return,
    Ro,
    Rw,
    Disjoint,
    Ptr,
    Void,
    I64,
    U64,
    I32,
    U8,
    F16,
    F32,
    Vec8F,
    Vec8I32,
    Mask8,

    // Punctuation & operators
    At,       // @
    LParen,   // (
    RParen,   // )
    LBrace,   // {
    RBrace,   // }
    LBracket, // [
    RBracket, // ]
    Comma,    // ,
    Colon,    // :
    Semi,     // ;
    Arrow,    // ->
    Dot,      // .
    DotDot,   // ..
    Eq,       // =
    EqEq,     // ==
    Ne,       // !=
    Lt,       // <
    Le,       // <=
    Gt,       // >
    Ge,       // >=
    Plus,     // +
    Minus,    // -
    Star,     // *
    Shl,      // <<
    Shr,      // >>
    Amp,      // &
    Pipe,     // |
    Caret,    // ^

    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    span: Span,
}

struct Lexer<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let ch = self.bytes.get(self.pos).copied()?;
        self.pos += 1;
        if ch == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_whitespace_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.advance();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'/') && self.peek_at(1) == Some(b'/') {
                while let Some(b) = self.advance() {
                    if b == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn tokenize(mut self) -> Result<Vec<Token>, String> {
        let mut tokens = Vec::new();
        loop {
            self.skip_whitespace_and_comments();
            let span = Span {
                line: self.line,
                col: self.col,
            };
            let Some(ch) = self.peek() else {
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    span,
                });
                break;
            };

            if ch.is_ascii_alphabetic() || ch == b'_' {
                tokens.push(self.lex_ident(span));
                continue;
            }
            if ch.is_ascii_digit() {
                tokens.push(self.lex_number(span)?);
                continue;
            }

            self.advance();
            let kind = match ch {
                b'@' => TokenKind::At,
                b'(' => TokenKind::LParen,
                b')' => TokenKind::RParen,
                b'{' => TokenKind::LBrace,
                b'}' => TokenKind::RBrace,
                b'[' => TokenKind::LBracket,
                b']' => TokenKind::RBracket,
                b',' => TokenKind::Comma,
                b':' => TokenKind::Colon,
                b';' => TokenKind::Semi,
                b'+' => TokenKind::Plus,
                b'*' => TokenKind::Star,
                b'&' => TokenKind::Amp,
                b'|' => TokenKind::Pipe,
                b'^' => TokenKind::Caret,
                b'-' => {
                    if self.peek() == Some(b'>') {
                        self.advance();
                        TokenKind::Arrow
                    } else {
                        TokenKind::Minus
                    }
                }
                b'.' => {
                    if self.peek() == Some(b'.') {
                        self.advance();
                        TokenKind::DotDot
                    } else {
                        TokenKind::Dot
                    }
                }
                b'=' => {
                    if self.peek() == Some(b'=') {
                        self.advance();
                        TokenKind::EqEq
                    } else {
                        TokenKind::Eq
                    }
                }
                b'!' => {
                    if self.peek() == Some(b'=') {
                        self.advance();
                        TokenKind::Ne
                    } else {
                        return Err(format!("{span}: unexpected '!' (expected '!=')"));
                    }
                }
                b'<' => match self.peek() {
                    Some(b'=') => {
                        self.advance();
                        TokenKind::Le
                    }
                    Some(b'<') => {
                        self.advance();
                        TokenKind::Shl
                    }
                    _ => TokenKind::Lt,
                },
                b'>' => match self.peek() {
                    Some(b'=') => {
                        self.advance();
                        TokenKind::Ge
                    }
                    Some(b'>') => {
                        self.advance();
                        TokenKind::Shr
                    }
                    _ => TokenKind::Gt,
                },
                _ => {
                    return Err(format!(
                        "{span}: unexpected character '{}'",
                        ch as char
                    ));
                }
            };
            tokens.push(Token { kind, span });
        }
        Ok(tokens)
    }

    fn lex_ident(&mut self, span: Span) -> Token {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.advance();
            } else {
                break;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        let kind = match text {
            "kernel" => TokenKind::Kernel,
            "spec" => TokenKind::Spec,
            "const" => TokenKind::Const,
            "let" => TokenKind::Let,
            "var" => TokenKind::Var,
            "unroll" => TokenKind::Unroll,
            "in" => TokenKind::In,
            "loop" => TokenKind::Loop,
            "step" => TokenKind::Step,
            "branch" => TokenKind::Branch,
            "else" => TokenKind::Else,
            "return" => TokenKind::Return,
            "ro" => TokenKind::Ro,
            "rw" => TokenKind::Rw,
            "disjoint" => TokenKind::Disjoint,
            "ptr" => TokenKind::Ptr,
            "void" => TokenKind::Void,
            "i64" => TokenKind::I64,
            "u64" => TokenKind::U64,
            "i32" => TokenKind::I32,
            "u8" => TokenKind::U8,
            "f16" => TokenKind::F16,
            "f32" => TokenKind::F32,
            "vec8f" => TokenKind::Vec8F,
            "vec8i32" => TokenKind::Vec8I32,
            "mask8" => TokenKind::Mask8,
            _ => TokenKind::Ident(text.to_string()),
        };
        Token { kind, span }
    }

    fn lex_number(&mut self, span: Span) -> Result<Token, String> {
        let start = self.pos;
        let mut is_float = false;

        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.advance();
            } else {
                break;
            }
        }

        // Only consume '.' as a decimal point when followed by a digit so that
        // range syntax like `0..4` lexes as `Int(0)`, `DotDot`, `Int(4)`.
        if self.peek() == Some(b'.') && self.peek_at(1).is_some_and(|b| b.is_ascii_digit()) {
            is_float = true;
            self.advance();
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.advance();
                } else {
                    break;
                }
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.advance();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.advance();
            }
            let exp_start = self.pos;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    self.advance();
                } else {
                    break;
                }
            }
            if self.pos == exp_start {
                return Err(format!("{span}: invalid float exponent"));
            }
        }

        let text = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
        if is_float {
            let val: f32 = text
                .parse()
                .map_err(|_| format!("{span}: invalid float literal '{text}'"))?;
            Ok(Token {
                kind: TokenKind::Float(val),
                span,
            })
        } else {
            let val: i64 = text
                .parse()
                .map_err(|_| format!("{span}: invalid integer literal '{text}'"))?;
            Ok(Token {
                kind: TokenKind::Int(val),
                span,
            })
        }
    }
}

// ============================================================================
// AST
// ============================================================================

#[derive(Debug, Clone)]
struct AstKernel {
    is_spec: bool,
    name: String,
    target: String,
    budget: RegBudget,
    params: Vec<AstParam>,
    ret_ty: Type,
    body: Vec<Stmt>,
    span: Span,
}

#[derive(Debug, Clone)]
struct AstParam {
    name: String,
    ty: Type,
    access: Option<RegionAccess>,
    align: Option<u32>,
    disjoint_from: Vec<String>,
    span: Span,
}

#[derive(Debug, Clone)]
enum Stmt {
    Const {
        name: String,
        value: Expr,
        #[allow(dead_code)]
        span: Span,
    },
    Let {
        name: String,
        ty: Option<Type>,
        init: Expr,
        span: Span,
    },
    Var {
        name: String,
        array_len: Option<Expr>,
        ty: Option<Type>,
        init: Expr,
        span: Span,
    },
    Assign {
        name: String,
        index: Option<Expr>,
        value: Expr,
        span: Span,
    },
    Unroll {
        var: String,
        start: Expr,
        end: Expr,
        body: Vec<Stmt>,
        span: Span,
    },
    Loop {
        var: String,
        start: Expr,
        end: Expr,
        step: Option<Expr>,
        align: Option<Expr>,
        body: Vec<Stmt>,
        span: Span,
    },
    Branch {
        cond: Expr,
        prob: f32,
        then_body: Vec<Stmt>,
        else_body: Option<Vec<Stmt>>,
        span: Span,
    },
    CallStmt {
        name: String,
        args: Vec<Expr>,
        span: Span,
    },
    Return {
        value: Option<Expr>,
        span: Span,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Shl,
    Shr,
    BitAnd,
    BitXor,
    BitOr,
}

#[derive(Debug, Clone)]
enum Expr {
    Int(i64, Span),
    Float(f32, Span),
    Var(String, Span),
    Index {
        name: String,
        index: Box<Expr>,
        span: Span,
    },
    Neg(Box<Expr>, Span),
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    Cmp {
        op: CmpOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
        span: Span,
    },
    Call {
        name: String,
        args: Vec<Expr>,
        span: Span,
    },
    TargetProp {
        prop: String,
        span: Span,
    },
    TargetCall {
        method: String,
        elem_ty: Option<String>,
        pos_args: Vec<Expr>,
        kw_args: Vec<(String, Expr)>,
        span: Span,
    },
}

impl Expr {
    fn span(&self) -> Span {
        match self {
            Expr::Int(_, s)
            | Expr::Float(_, s)
            | Expr::Var(_, s)
            | Expr::Index { span: s, .. }
            | Expr::Neg(_, s)
            | Expr::Binary { span: s, .. }
            | Expr::Cmp { span: s, .. }
            | Expr::Call { span: s, .. }
            | Expr::TargetProp { span: s, .. }
            | Expr::TargetCall { span: s, .. } => *s,
        }
    }
}

// ============================================================================
// Recursive-Descent Parser
// ============================================================================

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.tokens[self.pos].kind
    }

    fn peek_kind_at(&self, offset: usize) -> Option<&TokenKind> {
        self.tokens.get(self.pos + offset).map(|t| &t.kind)
    }

    fn advance(&mut self) -> Token {
        let tok = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: &TokenKind) -> Result<Token, String> {
        if self.peek_kind() == expected {
            Ok(self.advance())
        } else {
            let tok = self.peek();
            Err(format!(
                "{}: expected {:?}, found {:?}",
                tok.span, expected, tok.kind
            ))
        }
    }

    fn expect_ident(&mut self) -> Result<(String, Span), String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(name) => {
                self.advance();
                Ok((name, tok.span))
            }
            _ => Err(format!(
                "{}: expected identifier, found {:?}",
                tok.span, tok.kind
            )),
        }
    }

    fn expect_int(&mut self) -> Result<(i64, Span), String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(v) => {
                self.advance();
                Ok((v, tok.span))
            }
            _ => Err(format!(
                "{}: expected integer literal, found {:?}",
                tok.span, tok.kind
            )),
        }
    }

    fn expect_float(&mut self) -> Result<(f32, Span), String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Float(v) => {
                self.advance();
                Ok((v, tok.span))
            }
            TokenKind::Int(v) => {
                self.advance();
                Ok((v as f32, tok.span))
            }
            _ => Err(format!(
                "{}: expected float literal, found {:?}",
                tok.span, tok.kind
            )),
        }
    }

    fn parse_module(&mut self) -> Result<Vec<AstKernel>, String> {
        let mut kernels = Vec::new();
        while *self.peek_kind() != TokenKind::Eof {
            kernels.push(self.parse_kernel()?);
        }
        Ok(kernels)
    }

    fn parse_kernel(&mut self) -> Result<AstKernel, String> {
        let mut target = "zen3".to_string();
        let mut budget = RegBudget::default();

        while *self.peek_kind() == TokenKind::At {
            self.advance();
            let (attr_name, attr_span) = self.expect_ident()?;
            self.expect(&TokenKind::LParen)?;
            match attr_name.as_str() {
                "target" => {
                    let (t, _) = self.expect_ident()?;
                    target = t;
                }
                "max_live_vec" => {
                    let (n, n_span) = self.expect_int()?;
                    if n < 0 {
                        return Err(format!("{n_span}: max_live_vec must be non-negative"));
                    }
                    budget.max_live_vec = Some(n as usize);
                }
                "max_live_gpr" => {
                    let (n, n_span) = self.expect_int()?;
                    if n < 0 {
                        return Err(format!("{n_span}: max_live_gpr must be non-negative"));
                    }
                    budget.max_live_gpr = Some(n as usize);
                }
                _ => {
                    return Err(format!("{attr_span}: unknown attribute '@{attr_name}'"));
                }
            }
            self.expect(&TokenKind::RParen)?;
        }

        let (is_spec, k_tok) = match self.peek_kind() {
            TokenKind::Kernel => (false, self.advance()),
            TokenKind::Spec => (true, self.advance()),
            _ => {
                let tok = self.peek();
                return Err(format!(
                    "{}: expected 'kernel' or 'spec', found {:?}",
                    tok.span, tok.kind
                ));
            }
        };
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::LParen)?;

        let mut params = Vec::new();
        while *self.peek_kind() != TokenKind::RParen {
            params.push(self.parse_param()?);
            if *self.peek_kind() == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;

        let ret_ty = if *self.peek_kind() == TokenKind::Arrow {
            self.advance();
            let (ty, align) = self.parse_type()?;
            if align.is_some() {
                return Err(format!(
                    "{}: alignment attribute is not valid on return type",
                    k_tok.span
                ));
            }
            ty
        } else {
            Type::Void
        };

        let body = self.parse_block()?;
        Ok(AstKernel {
            is_spec,
            name,
            target,
            budget,
            params,
            ret_ty,
            body,
            span: k_tok.span,
        })
    }

    fn parse_param(&mut self) -> Result<AstParam, String> {
        let (name, span) = self.expect_ident()?;
        self.expect(&TokenKind::Colon)?;

        let access = match self.peek_kind() {
            TokenKind::Ro => {
                self.advance();
                Some(RegionAccess::ReadOnly)
            }
            TokenKind::Rw => {
                self.advance();
                Some(RegionAccess::ReadWrite)
            }
            _ => None,
        };

        let (ty, align) = self.parse_type()?;

        let mut disjoint_from = Vec::new();
        if *self.peek_kind() == TokenKind::Disjoint {
            self.advance();
            self.expect(&TokenKind::LParen)?;
            while *self.peek_kind() != TokenKind::RParen {
                let (other, _) = self.expect_ident()?;
                disjoint_from.push(other);
                if *self.peek_kind() == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::RParen)?;
        }

        Ok(AstParam {
            name,
            ty,
            access,
            align,
            disjoint_from,
            span,
        })
    }

    fn parse_type(&mut self) -> Result<(Type, Option<u32>), String> {
        let tok = self.advance();
        match tok.kind {
            TokenKind::I64 => Ok((Type::I64, None)),
            TokenKind::U64 => Ok((Type::U64, None)),
            TokenKind::F32 => Ok((Type::F32, None)),
            TokenKind::Vec8F => Ok((Type::Vec8F, None)),
            TokenKind::Vec8I32 => Ok((Type::Vec8I32, None)),
            TokenKind::Mask8 => Ok((Type::Mask8, None)),
            TokenKind::Void => Ok((Type::Void, None)),
            TokenKind::Ptr => {
                self.expect(&TokenKind::Lt)?;
                let elem_tok = self.advance();
                let ptr_ty = match elem_tok.kind {
                    TokenKind::F32 => Type::PtrF32,
                    TokenKind::I64 => Type::PtrI64,
                    TokenKind::I32 => Type::PtrI32,
                    TokenKind::U8 => Type::PtrU8,
                    TokenKind::F16 => Type::PtrF16,
                    _ => {
                        return Err(format!(
                            "{}: unsupported pointer element type {:?} (expected f32, i64, i32, u8, or f16)",
                            elem_tok.span, elem_tok.kind
                        ));
                    }
                };
                let mut align = None;
                if *self.peek_kind() == TokenKind::Comma {
                    self.advance();
                    let (key, key_span) = self.expect_ident()?;
                    if key != "align" {
                        return Err(format!(
                            "{key_span}: expected 'align' in pointer type, found '{key}'"
                        ));
                    }
                    self.expect(&TokenKind::Eq)?;
                    let (val, val_span) = self.expect_int()?;
                    if val <= 0 || val > u32::MAX as i64 {
                        return Err(format!("{val_span}: invalid alignment value {val}"));
                    }
                    align = Some(val as u32);
                }
                self.expect(&TokenKind::Gt)?;
                Ok((ptr_ty, align))
            }
            _ => Err(format!(
                "{}: expected type, found {:?}",
                tok.span, tok.kind
            )),
        }
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&TokenKind::LBrace)?;
        let mut stmts = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace {
            if *self.peek_kind() == TokenKind::Eof {
                return Err(format!("{}: unexpected EOF inside block", self.peek().span));
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek_kind() {
            TokenKind::Const => self.parse_const_stmt(),
            TokenKind::Let => self.parse_let_stmt(),
            TokenKind::Var => self.parse_var_stmt(),
            TokenKind::Unroll => self.parse_unroll_stmt(),
            TokenKind::Loop => self.parse_loop_stmt(),
            TokenKind::Branch => self.parse_branch_stmt(),
            TokenKind::Return => self.parse_return_stmt(),
            TokenKind::Ident(_) => self.parse_ident_stmt(),
            _ => {
                let tok = self.peek();
                Err(format!(
                    "{}: unexpected token {:?} at start of statement",
                    tok.span, tok.kind
                ))
            }
        }
    }

    fn parse_const_stmt(&mut self) -> Result<Stmt, String> {
        let tok = self.expect(&TokenKind::Const)?;
        let (name, _) = self.expect_ident()?;
        self.expect(&TokenKind::Eq)?;
        let value = self.parse_expr()?;
        self.expect(&TokenKind::Semi)?;
        Ok(Stmt::Const {
            name,
            value,
            span: tok.span,
        })
    }

    fn parse_let_stmt(&mut self) -> Result<Stmt, String> {
        let tok = self.expect(&TokenKind::Let)?;
        let (name, _) = self.expect_ident()?;
        let ty = if *self.peek_kind() == TokenKind::Colon {
            self.advance();
            Some(self.parse_type()?.0)
        } else {
            None
        };
        self.expect(&TokenKind::Eq)?;
        let init = self.parse_expr()?;
        self.expect(&TokenKind::Semi)?;
        Ok(Stmt::Let {
            name,
            ty,
            init,
            span: tok.span,
        })
    }

    fn parse_var_stmt(&mut self) -> Result<Stmt, String> {
        let tok = self.expect(&TokenKind::Var)?;
        let (name, _) = self.expect_ident()?;
        let array_len = if *self.peek_kind() == TokenKind::LBracket {
            self.advance();
            let len_expr = self.parse_expr()?;
            self.expect(&TokenKind::RBracket)?;
            Some(len_expr)
        } else {
            None
        };
        let ty = if *self.peek_kind() == TokenKind::Colon {
            self.advance();
            Some(self.parse_type()?.0)
        } else {
            None
        };
        self.expect(&TokenKind::Eq)?;
        let init = self.parse_expr()?;
        self.expect(&TokenKind::Semi)?;
        Ok(Stmt::Var {
            name,
            array_len,
            ty,
            init,
            span: tok.span,
        })
    }

    fn parse_unroll_stmt(&mut self) -> Result<Stmt, String> {
        let tok = self.expect(&TokenKind::Unroll)?;
        let (var, _) = self.expect_ident()?;
        self.expect(&TokenKind::In)?;
        let start = self.parse_expr()?;
        self.expect(&TokenKind::DotDot)?;
        let end = self.parse_expr()?;
        let body = self.parse_block()?;
        Ok(Stmt::Unroll {
            var,
            start,
            end,
            body,
            span: tok.span,
        })
    }

    fn parse_loop_stmt(&mut self) -> Result<Stmt, String> {
        let tok = self.expect(&TokenKind::Loop)?;
        let (var, _) = self.expect_ident()?;
        self.expect(&TokenKind::In)?;
        let start = self.parse_expr()?;
        self.expect(&TokenKind::DotDot)?;
        let end = self.parse_expr()?;

        let mut step = None;
        let mut align = None;
        loop {
            match self.peek_kind() {
                TokenKind::Step => {
                    self.advance();
                    step = Some(self.parse_expr()?);
                }
                TokenKind::Ident(s) if s == "align" => {
                    self.advance();
                    self.expect(&TokenKind::Eq)?;
                    align = Some(self.parse_expr()?);
                }
                _ => break,
            }
        }

        let body = self.parse_block()?;
        Ok(Stmt::Loop {
            var,
            start,
            end,
            step,
            align,
            body,
            span: tok.span,
        })
    }

    fn parse_branch_stmt(&mut self) -> Result<Stmt, String> {
        let tok = self.expect(&TokenKind::Branch)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        let mut prob = 0.5f32;
        if *self.peek_kind() == TokenKind::Comma {
            self.advance();
            let (key, key_span) = self.expect_ident()?;
            if key != "prob" {
                return Err(format!(
                    "{key_span}: expected 'prob' in branch(), found '{key}'"
                ));
            }
            self.expect(&TokenKind::Eq)?;
            let (p, p_span) = self.expect_float()?;
            if !(0.0..=1.0).contains(&p) {
                return Err(format!(
                    "{p_span}: branch probability must be in [0.0, 1.0], got {p}"
                ));
            }
            prob = p;
        }
        self.expect(&TokenKind::RParen)?;
        let then_body = self.parse_block()?;
        let else_body = if *self.peek_kind() == TokenKind::Else {
            self.advance();
            Some(self.parse_block()?)
        } else {
            None
        };
        Ok(Stmt::Branch {
            cond,
            prob,
            then_body,
            else_body,
            span: tok.span,
        })
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, String> {
        let tok = self.expect(&TokenKind::Return)?;
        if *self.peek_kind() == TokenKind::Semi {
            self.advance();
            return Ok(Stmt::Return {
                value: None,
                span: tok.span,
            });
        }
        let value = self.parse_expr()?;
        self.expect(&TokenKind::Semi)?;
        Ok(Stmt::Return {
            value: Some(value),
            span: tok.span,
        })
    }

    fn parse_ident_stmt(&mut self) -> Result<Stmt, String> {
        let (name, span) = self.expect_ident()?;
        match self.peek_kind() {
            TokenKind::LParen => {
                let args = self.parse_arg_list()?;
                self.expect(&TokenKind::Semi)?;
                Ok(Stmt::CallStmt { name, args, span })
            }
            TokenKind::LBracket => {
                self.advance();
                let index = self.parse_expr()?;
                self.expect(&TokenKind::RBracket)?;
                self.expect(&TokenKind::Eq)?;
                let value = self.parse_expr()?;
                self.expect(&TokenKind::Semi)?;
                Ok(Stmt::Assign {
                    name,
                    index: Some(index),
                    value,
                    span,
                })
            }
            TokenKind::Eq => {
                self.advance();
                let value = self.parse_expr()?;
                self.expect(&TokenKind::Semi)?;
                Ok(Stmt::Assign {
                    name,
                    index: None,
                    value,
                    span,
                })
            }
            _ => {
                let tok = self.peek();
                Err(format!(
                    "{}: expected '=', '[', or '(' after '{name}', found {:?}",
                    tok.span, tok.kind
                ))
            }
        }
    }

    fn parse_arg_list(&mut self) -> Result<Vec<Expr>, String> {
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while *self.peek_kind() != TokenKind::RParen {
            args.push(self.parse_expr()?);
            if *self.peek_kind() == TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(args)
    }

    // --- Expression precedence climbing ---

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_cmp()
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let lhs = self.parse_bitor()?;
        let op = match self.peek_kind() {
            TokenKind::EqEq => Some(CmpOp::Eq),
            TokenKind::Ne => Some(CmpOp::Ne),
            TokenKind::Lt => Some(CmpOp::Lt),
            TokenKind::Le => Some(CmpOp::Le),
            TokenKind::Gt => Some(CmpOp::Gt),
            TokenKind::Ge => Some(CmpOp::Ge),
            _ => None,
        };
        if let Some(op) = op {
            let tok = self.advance();
            let rhs = self.parse_bitor()?;
            Ok(Expr::Cmp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
                span: tok.span,
            })
        } else {
            Ok(lhs)
        }
    }

    fn parse_bitor(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_bitxor()?;
        while *self.peek_kind() == TokenKind::Pipe {
            let tok = self.advance();
            let rhs = self.parse_bitxor()?;
            expr = Expr::Binary {
                op: BinOp::BitOr,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span: tok.span,
            };
        }
        Ok(expr)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_bitand()?;
        while *self.peek_kind() == TokenKind::Caret {
            let tok = self.advance();
            let rhs = self.parse_bitand()?;
            expr = Expr::Binary {
                op: BinOp::BitXor,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span: tok.span,
            };
        }
        Ok(expr)
    }

    fn parse_bitand(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_shift()?;
        while *self.peek_kind() == TokenKind::Amp {
            let tok = self.advance();
            let rhs = self.parse_shift()?;
            expr = Expr::Binary {
                op: BinOp::BitAnd,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span: tok.span,
            };
        }
        Ok(expr)
    }

    fn parse_shift(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_add()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Shl => BinOp::Shl,
                TokenKind::Shr => BinOp::Shr,
                _ => break,
            };
            let tok = self.advance();
            let rhs = self.parse_add()?;
            expr = Expr::Binary {
                op,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span: tok.span,
            };
        }
        Ok(expr)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_mul()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            let tok = self.advance();
            let rhs = self.parse_mul()?;
            expr = Expr::Binary {
                op,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span: tok.span,
            };
        }
        Ok(expr)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_unary()?;
        while *self.peek_kind() == TokenKind::Star {
            let tok = self.advance();
            let rhs = self.parse_unary()?;
            expr = Expr::Binary {
                op: BinOp::Mul,
                lhs: Box::new(expr),
                rhs: Box::new(rhs),
                span: tok.span,
            };
        }
        Ok(expr)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if *self.peek_kind() == TokenKind::Minus {
            let tok = self.advance();
            let inner = self.parse_unary()?;
            Ok(Expr::Neg(Box::new(inner), tok.span))
        } else {
            self.parse_primary()
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(v) => {
                self.advance();
                Ok(Expr::Int(v, tok.span))
            }
            TokenKind::Float(v) => {
                self.advance();
                Ok(Expr::Float(v, tok.span))
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(inner)
            }
            TokenKind::Ident(name) => {
                self.advance();
                if name == "target" && *self.peek_kind() == TokenKind::Dot {
                    self.advance();
                    let (member, member_span) = self.expect_ident()?;
                    if *self.peek_kind() == TokenKind::LParen {
                        self.parse_target_call(member, tok.span)
                    } else {
                        Ok(Expr::TargetProp {
                            prop: member,
                            span: member_span,
                        })
                    }
                } else if *self.peek_kind() == TokenKind::LParen {
                    let args = self.parse_arg_list()?;
                    Ok(Expr::Call {
                        name,
                        args,
                        span: tok.span,
                    })
                } else if *self.peek_kind() == TokenKind::LBracket {
                    self.advance();
                    let index = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    Ok(Expr::Index {
                        name,
                        index: Box::new(index),
                        span: tok.span,
                    })
                } else {
                    Ok(Expr::Var(name, tok.span))
                }
            }
            _ => {
                // Keep a helpful error if a keyword was accidentally used as an expression.
                let next_hint = self.peek_kind_at(1);
                Err(format!(
                    "{}: expected expression, found {:?} (next: {:?})",
                    tok.span, tok.kind, next_hint
                ))
            }
        }
    }

    fn parse_target_call(&mut self, method: String, span: Span) -> Result<Expr, String> {
        self.expect(&TokenKind::LParen)?;
        let mut elem_ty = None;
        let mut pos_args = Vec::new();
        let mut kw_args = Vec::new();

        if *self.peek_kind() != TokenKind::RParen {
            let first_ty = match self.peek_kind() {
                TokenKind::F32 => Some("f32"),
                TokenKind::I32 => Some("i32"),
                TokenKind::F16 => Some("f16"),
                TokenKind::U8 => Some("u8"),
                TokenKind::I64 => Some("i64"),
                TokenKind::U64 => Some("u64"),
                _ => None,
            };
            if let Some(ty_name) = first_ty {
                self.advance();
                elem_ty = Some(ty_name.to_string());
                if *self.peek_kind() == TokenKind::Comma {
                    self.advance();
                }
            }

            while *self.peek_kind() != TokenKind::RParen {
                if matches!(self.peek_kind(), TokenKind::Ident(_))
                    && self.peek_kind_at(1) == Some(&TokenKind::Eq)
                {
                    let (kw_name, _) = self.expect_ident()?;
                    self.expect(&TokenKind::Eq)?;
                    let val = self.parse_expr()?;
                    kw_args.push((kw_name, val));
                } else {
                    pos_args.push(self.parse_expr()?);
                }
                if *self.peek_kind() == TokenKind::Comma {
                    self.advance();
                } else {
                    break;
                }
            }
        }

        self.expect(&TokenKind::RParen)?;
        Ok(Expr::TargetCall {
            method,
            elem_ty,
            pos_args,
            kw_args,
            span,
        })
    }
}

// ============================================================================
// IR Lowerer
// ============================================================================

#[derive(Debug, Clone)]
enum Binding {
    /// Immutable runtime VReg (`let`, kernel param, loop induction var).
    Val(VReg),
    /// Mutable runtime VReg (`var x = ...`).
    MutVar(VReg),
    /// Compile-time integer constant (`unroll` var or constant `let`).
    ConstI64(i64),
    /// Fixed-size array of mutable VRegs (`var acc[4]: vec8f = ...`).
    VarArray(Vec<VReg>),
}

struct Lowerer {
    ret_ty: Type,
    target_profile: TargetProfile,
    max_live_vec: Option<usize>,
    resolved_unrolls: Vec<ResolvedUnroll>,
    vreg_types: Vec<Type>,
    blocks: Vec<BasicBlock>,
    block_terminated: Vec<bool>,
    cur_block: BlockId,
    scopes: Vec<HashMap<String, Binding>>,
    /// Tracks VRegs that point to `ReadOnly` memory regions so writes fail statically.
    readonly_ptrs: HashSet<VReg>,
    next_label_id: u32,
}

fn lower_kernel(ast: AstKernel) -> Result<Kernel, String> {
    let mut lowerer = Lowerer {
        ret_ty: ast.ret_ty,
        target_profile: TargetProfile::from_name(&ast.target),
        max_live_vec: ast.budget.max_live_vec,
        resolved_unrolls: Vec::new(),
        vreg_types: Vec::new(),
        blocks: Vec::new(),
        block_terminated: Vec::new(),
        cur_block: BlockId(0),
        scopes: vec![HashMap::new()],
        readonly_ptrs: HashSet::new(),
        next_label_id: 0,
    };

    let entry = lowerer.new_block("entry".to_string(), None, false);
    lowerer.cur_block = entry;

    let mut params = Vec::with_capacity(ast.params.len());
    let mut seen_params = HashSet::new();
    for p in ast.params {
        if !seen_params.insert(p.name.clone()) {
            return Err(format!("{}: duplicate parameter '{}'", p.span, p.name));
        }
        let vreg = lowerer.alloc_vreg(p.ty);
        if p.access == Some(RegionAccess::ReadOnly) {
            lowerer.readonly_ptrs.insert(vreg);
        }
        lowerer.define(p.name.clone(), Binding::Val(vreg));
        params.push(Param {
            name: p.name,
            ty: p.ty,
            vreg,
            access: p.access,
            align: p.align,
            disjoint_from: p.disjoint_from,
        });
    }

    lowerer.lower_stmts(&ast.body)?;

    if !lowerer.is_terminated() {
        if lowerer.ret_ty == Type::Void {
            lowerer.terminate(Terminator::Return(None));
        } else {
            return Err(format!(
                "{}: non-void {} '{}' is missing a return statement",
                ast.span,
                if ast.is_spec { "spec" } else { "kernel" },
                ast.name
            ));
        }
    }

    Ok(Kernel {
        name: ast.name,
        target: ast.target,
        budget: ast.budget,
        params,
        ret_ty: ast.ret_ty,
        vreg_types: lowerer.vreg_types,
        blocks: lowerer.blocks,
        resolved_unrolls: lowerer.resolved_unrolls,
    })
}

impl Lowerer {
    fn alloc_vreg(&mut self, ty: Type) -> VReg {
        let id = VReg(self.vreg_types.len() as u32);
        self.vreg_types.push(ty);
        id
    }

    fn vreg_ty(&self, v: VReg) -> Type {
        self.vreg_types[v.0 as usize]
    }

    fn new_block(&mut self, label: String, align: Option<u32>, is_loop_body: bool) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        self.blocks.push(BasicBlock {
            id,
            label,
            align,
            is_loop_body,
            insts: Vec::new(),
            term: Terminator::Return(None),
        });
        self.block_terminated.push(false);
        id
    }

    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.next_label_id;
        self.next_label_id += 1;
        format!("{prefix}_{id}")
    }

    fn emit(&mut self, inst: Inst) {
        self.blocks[self.cur_block.0 as usize].insts.push(inst);
    }

    fn is_terminated(&self) -> bool {
        self.block_terminated[self.cur_block.0 as usize]
    }

    fn terminate(&mut self, term: Terminator) {
        let idx = self.cur_block.0 as usize;
        self.blocks[idx].term = term;
        self.block_terminated[idx] = true;
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn define(&mut self, name: String, binding: Binding) {
        self.scopes.last_mut().unwrap().insert(name, binding);
    }

    fn lookup(&self, name: &str) -> Option<&Binding> {
        for scope in self.scopes.iter().rev() {
            if let Some(b) = scope.get(name) {
                return Some(b);
            }
        }
        None
    }

    // --- Compile-time integer evaluation ---

    fn elem_type_bytes(ty: &str) -> Option<usize> {
        match ty {
            "u8" => Some(1),
            "f16" => Some(2),
            "f32" | "i32" => Some(4),
            "i64" | "u64" => Some(8),
            _ => None,
        }
    }

    fn eval_target_prop(&self, prop: &str, span: Span) -> Result<i64, String> {
        match prop {
            "cache_line" => Ok(self.target_profile.cache_line_bytes as i64),
            "dsb_align" => Ok(self.target_profile.dsb_align as i64),
            "max_vec_regs" => Ok(self.target_profile.alloc_vec_regs as i64),
            _ => Err(format!(
                "{span}: unknown target property 'target.{prop}' (expected cache_line, dsb_align, or max_vec_regs)"
            )),
        }
    }

    fn eval_target_call(
        &self,
        method: &str,
        elem_ty: Option<&str>,
        pos_args: &[Expr],
        kw_args: &[(String, Expr)],
        span: Span,
    ) -> Result<(i64, Option<String>), String> {
        match method {
            "vec_lanes" => {
                if !pos_args.is_empty() || !kw_args.is_empty() {
                    return Err(format!(
                        "{span}: target.vec_lanes() expects a single element type argument (e.g. target.vec_lanes(f32))"
                    ));
                }
                let ty_name = elem_ty.ok_or_else(|| {
                    format!(
                        "{span}: target.vec_lanes() requires an element type (f32, i32, f16, u8, or i64)"
                    )
                })?;
                let elem_bytes = Self::elem_type_bytes(ty_name).ok_or_else(|| {
                    format!("{span}: unsupported element type '{ty_name}' in target.vec_lanes()")
                })?;
                Ok((self.target_profile.vec_lanes(elem_bytes) as i64, None))
            }
            "auto_unroll" => {
                let ty_name = elem_ty.ok_or_else(|| {
                    format!(
                        "{span}: target.auto_unroll() requires an element type as its first argument (e.g. target.auto_unroll(f32, chains=1, invariants=2))"
                    )
                })?;
                let elem_bytes = Self::elem_type_bytes(ty_name).ok_or_else(|| {
                    format!("{span}: unsupported element type '{ty_name}' in target.auto_unroll()")
                })?;
                if pos_args.len() > 3 {
                    return Err(format!(
                        "{span}: target.auto_unroll() accepts at most 3 positional arguments after element type (chains, invariants, temps)"
                    ));
                }

                let mut chains: usize = 1;
                let mut invariants: usize = 0;
                let mut temps: usize = 3;

                for (idx, arg) in pos_args.iter().enumerate() {
                    let v = self.eval_const_i64(arg, "target.auto_unroll() argument")?;
                    if v < 0 {
                        return Err(format!(
                            "{}: target.auto_unroll() argument must be non-negative, got {v}",
                            arg.span()
                        ));
                    }
                    match idx {
                        0 => chains = v as usize,
                        1 => invariants = v as usize,
                        2 => temps = v as usize,
                        _ => unreachable!(),
                    }
                }

                for (k, arg) in kw_args {
                    let v = self.eval_const_i64(arg, &format!("target.auto_unroll() '{k}'"))?;
                    if v < 0 {
                        return Err(format!(
                            "{}: target.auto_unroll() '{k}' must be non-negative, got {v}",
                            arg.span()
                        ));
                    }
                    match k.as_str() {
                        "chains" => chains = v as usize,
                        "invariants" => invariants = v as usize,
                        "temps" | "temps_per_lane" => temps = v as usize,
                        _ => {
                            return Err(format!(
                                "{}: unknown keyword argument '{k}' in target.auto_unroll() (expected chains, invariants, or temps)",
                                arg.span()
                            ));
                        }
                    }
                }

                let mut profile = self.target_profile;
                if let Some(cap) = self.max_live_vec {
                    profile.alloc_vec_regs = profile.alloc_vec_regs.min(cap);
                }
                let (factor, reason) = profile.auto_unroll(elem_bytes, chains, invariants, temps);
                Ok((factor as i64, Some(reason)))
            }
            _ => Err(format!(
                "{span}: unknown target method 'target.{method}()' (expected vec_lanes or auto_unroll)"
            )),
        }
    }

    /// Evaluates `expr` as a compile-time `i64` constant if it depends only on
    /// literals, `target.*` queries, and `const` / `unroll` / constant `let` bindings.
    fn try_eval_const_i64(&self, expr: &Expr) -> Option<i64> {
        match expr {
            Expr::Int(v, _) => Some(*v),
            Expr::Var(name, _) => match self.lookup(name) {
                Some(Binding::ConstI64(v)) => Some(*v),
                _ => None,
            },
            Expr::TargetProp { prop, span } => self.eval_target_prop(prop, *span).ok(),
            Expr::TargetCall {
                method,
                elem_ty,
                pos_args,
                kw_args,
                span,
            } => self
                .eval_target_call(method, elem_ty.as_deref(), pos_args, kw_args, *span)
                .ok()
                .map(|(v, _)| v),
            Expr::Neg(inner, _) => self.try_eval_const_i64(inner)?.checked_neg(),
            Expr::Binary { op, lhs, rhs, .. } => {
                let a = self.try_eval_const_i64(lhs)?;
                let b = self.try_eval_const_i64(rhs)?;
                match op {
                    BinOp::Add => a.checked_add(b),
                    BinOp::Sub => a.checked_sub(b),
                    BinOp::Mul => a.checked_mul(b),
                    BinOp::Shl => u32::try_from(b).ok().and_then(|s| a.checked_shl(s)),
                    BinOp::Shr => u32::try_from(b)
                        .ok()
                        .and_then(|s| (a as u64).checked_shr(s))
                        .map(|v| v as i64),
                    BinOp::BitAnd => Some(a & b),
                    BinOp::BitXor => Some(a ^ b),
                    BinOp::BitOr => Some(a | b),
                }
            }
            _ => None,
        }
    }

    fn eval_const_i64(&self, expr: &Expr, context: &str) -> Result<i64, String> {
        self.try_eval_const_i64(expr).ok_or_else(|| {
            format!(
                "{}: {context} must be a compile-time integer constant",
                expr.span()
            )
        })
    }

    // --- Statements ---

    fn lower_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        for stmt in stmts {
            if self.is_terminated() {
                break;
            }
            self.lower_stmt(stmt)?;
        }
        Ok(())
    }

    fn lower_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Const { name, value, .. } => {
                let val = match value {
                    Expr::TargetProp { prop, span } => self.eval_target_prop(prop, *span)?,
                    Expr::TargetCall {
                        method,
                        elem_ty,
                        pos_args,
                        kw_args,
                        span,
                    } => {
                        let (v, reason) = self.eval_target_call(
                            method,
                            elem_ty.as_deref(),
                            pos_args,
                            kw_args,
                            *span,
                        )?;
                        if method == "auto_unroll" {
                            if let Some(reason) = reason {
                                self.resolved_unrolls.push(ResolvedUnroll {
                                    name: name.clone(),
                                    factor: v as usize,
                                    reason,
                                });
                            }
                        }
                        v
                    }
                    _ => self.eval_const_i64(value, &format!("const '{name}'"))?,
                };
                self.define(name.clone(), Binding::ConstI64(val));
                Ok(())
            }

            Stmt::Let {
                name,
                ty,
                init,
                span,
            } => {
                // Keep pure compile-time integer constants folded so expressions
                // like `let off = k * 8; load8(a, i + off)` fold into `disp`.
                if ty.is_none() || *ty == Some(Type::I64) {
                    if let Some(c) = self.try_eval_const_i64(init) {
                        self.define(name.clone(), Binding::ConstI64(c));
                        return Ok(());
                    }
                }
                let val = self.lower_expr(init)?;
                let val_ty = self.vreg_ty(val);
                if let Some(expected) = ty {
                    if *expected != val_ty {
                        return Err(format!(
                            "{span}: type mismatch in 'let {name}': expected {expected}, got {val_ty}"
                        ));
                    }
                }
                self.define(name.clone(), Binding::Val(val));
                Ok(())
            }

            Stmt::Var {
                name,
                array_len: None,
                ty,
                init,
                span,
            } => {
                let init_vreg = self.lower_expr(init)?;
                let init_ty = self.vreg_ty(init_vreg);
                let slot_ty = match ty {
                    Some(expected) => {
                        if *expected != init_ty {
                            return Err(format!(
                                "{span}: type mismatch in 'var {name}': expected {expected}, got {init_ty}"
                            ));
                        }
                        *expected
                    }
                    None => init_ty,
                };
                // Allocate a dedicated VReg for the mutable slot so loop
                // backedges naturally read and update the same VReg.
                let slot = self.alloc_vreg(slot_ty);
                if self.readonly_ptrs.contains(&init_vreg) {
                    self.readonly_ptrs.insert(slot);
                }
                self.emit(Inst::Mov {
                    dst: slot,
                    src: init_vreg,
                });
                self.define(name.clone(), Binding::MutVar(slot));
                Ok(())
            }

            Stmt::Var {
                name,
                array_len: Some(len_expr),
                ty,
                init,
                span,
            } => {
                let len = self.eval_const_i64(len_expr, "var array length")?;
                if len <= 0 {
                    return Err(format!("{span}: var array length must be positive"));
                }
                let mut slots = Vec::with_capacity(len as usize);
                for _ in 0..len {
                    let init_vreg = self.lower_expr(init)?;
                    let init_ty = self.vreg_ty(init_vreg);
                    let slot_ty = match ty {
                        Some(expected) => {
                            if *expected != init_ty {
                                return Err(format!(
                                    "{span}: type mismatch in 'var {name}[{len}]': expected {expected}, got {init_ty}"
                                ));
                            }
                            *expected
                        }
                        None => init_ty,
                    };
                    let slot = self.alloc_vreg(slot_ty);
                    if self.readonly_ptrs.contains(&init_vreg) {
                        self.readonly_ptrs.insert(slot);
                    }
                    self.emit(Inst::Mov {
                        dst: slot,
                        src: init_vreg,
                    });
                    slots.push(slot);
                }
                self.define(name.clone(), Binding::VarArray(slots));
                Ok(())
            }

            Stmt::Assign {
                name,
                index,
                value,
                span,
            } => {
                let dst = match (self.lookup(name).cloned(), index) {
                    (Some(Binding::MutVar(v)), None) => v,
                    (Some(Binding::VarArray(slots)), Some(idx_expr)) => {
                        let idx = self.eval_const_i64(idx_expr, "array index")?;
                        if idx < 0 || (idx as usize) >= slots.len() {
                            return Err(format!(
                                "{span}: index {idx} out of bounds for '{name}[{}]'",
                                slots.len()
                            ));
                        }
                        slots[idx as usize]
                    }
                    (Some(Binding::VarArray(_)), None) => {
                        return Err(format!("{span}: '{name}' is an array and must be indexed"));
                    }
                    (Some(Binding::MutVar(_)), Some(_)) => {
                        return Err(format!("{span}: '{name}' is not an array"));
                    }
                    (Some(Binding::Val(_) | Binding::ConstI64(_)), _) => {
                        return Err(format!(
                            "{span}: cannot assign to immutable binding '{name}' (declare with 'var')"
                        ));
                    }
                    (None, _) => {
                        return Err(format!("{span}: undefined variable '{name}'"));
                    }
                };

                let src = self.lower_expr(value)?;
                let dst_ty = self.vreg_ty(dst);
                let src_ty = self.vreg_ty(src);
                if dst_ty != src_ty {
                    return Err(format!(
                        "{span}: type mismatch assigning to '{name}': expected {dst_ty}, got {src_ty}"
                    ));
                }
                if self.readonly_ptrs.contains(&src) {
                    self.readonly_ptrs.insert(dst);
                }
                self.emit(Inst::Mov { dst, src });
                Ok(())
            }

            Stmt::Unroll {
                var,
                start,
                end,
                body,
                span,
            } => {
                let start_val = self.eval_const_i64(start, "unroll start")?;
                let end_val = self.eval_const_i64(end, "unroll end")?;
                if end_val < start_val {
                    return Err(format!(
                        "{span}: unroll end ({end_val}) is less than start ({start_val})"
                    ));
                }
                for k in start_val..end_val {
                    self.push_scope();
                    self.define(var.clone(), Binding::ConstI64(k));
                    self.lower_stmts(body)?;
                    self.pop_scope();
                    if self.is_terminated() {
                        break;
                    }
                }
                Ok(())
            }

            Stmt::Loop {
                var,
                start,
                end,
                step,
                align,
                body,
                span,
            } => self.lower_loop(var, start, end, step.as_ref(), align.as_ref(), body, *span),

            Stmt::Branch {
                cond,
                prob,
                then_body,
                else_body,
                span,
            } => self.lower_branch(cond, *prob, then_body, else_body.as_deref(), *span),

            Stmt::CallStmt { name, args, span } => self.lower_call_stmt(name, args, *span),

            Stmt::Return { value, span } => {
                match (value, self.ret_ty) {
                    (Some(_expr), Type::Void) => {
                        return Err(format!(
                            "{span}: cannot return a value from a void kernel"
                        ));
                    }
                    (None, Type::Void) => {
                        self.terminate(Terminator::Return(None));
                    }
                    (None, ty) => {
                        return Err(format!(
                            "{span}: expected return value of type {ty}"
                        ));
                    }
                    (Some(expr), expected) => {
                        let v = self.lower_expr(expr)?;
                        let actual = self.vreg_ty(v);
                        if actual != expected {
                            return Err(format!(
                                "{span}: return type mismatch: expected {expected}, got {actual}"
                            ));
                        }
                        self.terminate(Terminator::Return(Some(v)));
                    }
                }
                Ok(())
            }
        }
    }

    /// Lowers `loop i in start..end step S align=A { ... }` as a bottom-tested
    /// loop with a single conditional backedge per iteration.
    #[allow(clippy::too_many_arguments)]
    fn lower_loop(
        &mut self,
        var: &str,
        start: &Expr,
        end: &Expr,
        step: Option<&Expr>,
        align: Option<&Expr>,
        body: &[Stmt],
        span: Span,
    ) -> Result<(), String> {
        let align_u32 = match align {
            Some(a_expr) => {
                let val = self.eval_const_i64(a_expr, "loop alignment")?;
                if val <= 0 || val > u32::MAX as i64 {
                    return Err(format!("{}: invalid loop alignment {val}", a_expr.span()));
                }
                Some(val as u32)
            }
            None => None,
        };

        let start_val = self.lower_expr(start)?;
        self.expect_int_type(start_val, start.span(), "loop start")?;
        let end_val = self.lower_expr(end)?;
        self.expect_int_type(end_val, end.span(), "loop end")?;

        // Dedicated VReg for the induction variable so the loop backedge updates
        // it in-place without SSA phi nodes.
        let iv = self.alloc_vreg(Type::I64);
        self.emit(Inst::Mov {
            dst: iv,
            src: start_val,
        });

        let step_imm: Option<i32>;
        let step_vreg: Option<VReg>;
        match step {
            None => {
                step_imm = Some(1);
                step_vreg = None;
            }
            Some(s_expr) => {
                if let Some(c) = self.try_eval_const_i64(s_expr) {
                    if let Ok(c32) = i32::try_from(c) {
                        step_imm = Some(c32);
                        step_vreg = None;
                    } else {
                        step_imm = None;
                        step_vreg = Some(self.lower_expr(s_expr)?);
                    }
                } else {
                    let sv = self.lower_expr(s_expr)?;
                    self.expect_int_type(sv, s_expr.span(), "loop step")?;
                    step_imm = None;
                    step_vreg = Some(sv);
                }
            }
        }

        let body_label = self.fresh_label(&format!("loop_{var}_body"));
        let exit_label = self.fresh_label(&format!("loop_{var}_exit"));
        let body_bb = self.new_block(body_label, align_u32, true);
        let exit_bb = self.new_block(exit_label, None, false);

        // Pre-header guard: enter loop body only if `iv < end`.
        self.terminate(Terminator::BranchI64 {
            op: CmpOp::Lt,
            lhs: iv,
            rhs: end_val,
            prob_taken: 0.99,
            taken: body_bb,
            not_taken: exit_bb,
        });

        // Lower loop body.
        self.cur_block = body_bb;
        self.push_scope();
        self.define(var.to_string(), Binding::Val(iv));
        self.lower_stmts(body)?;
        self.pop_scope();

        // Bottom-tested latch: increment induction variable and branch back.
        if !self.is_terminated() {
            if let Some(imm) = step_imm {
                self.emit(Inst::AddImmI64 {
                    dst: iv,
                    a: iv,
                    imm,
                });
            } else if let Some(sv) = step_vreg {
                self.emit(Inst::AddI64 {
                    dst: iv,
                    a: iv,
                    b: sv,
                });
            } else {
                return Err(format!("{span}: internal error: missing loop step"));
            }
            self.terminate(Terminator::BranchI64 {
                op: CmpOp::Lt,
                lhs: iv,
                rhs: end_val,
                prob_taken: 0.99,
                taken: body_bb,
                not_taken: exit_bb,
            });
        }

        self.cur_block = exit_bb;
        Ok(())
    }

    fn lower_branch(
        &mut self,
        cond: &Expr,
        prob: f32,
        then_body: &[Stmt],
        else_body: Option<&[Stmt]>,
        span: Span,
    ) -> Result<(), String> {
        let Expr::Cmp { op, lhs, rhs, .. } = cond else {
            return Err(format!(
                "{span}: branch() condition must be a comparison (e.g. a > b)"
            ));
        };

        let lhs_v = self.lower_expr(lhs)?;
        let rhs_v = self.lower_expr(rhs)?;
        let lhs_ty = self.vreg_ty(lhs_v);
        let rhs_ty = self.vreg_ty(rhs_v);
        if lhs_ty != rhs_ty {
            return Err(format!(
                "{span}: branch comparison type mismatch: {lhs_ty} vs {rhs_ty}"
            ));
        }

        let then_label = self.fresh_label("branch_then");
        let then_bb = self.new_block(then_label, None, false);

        if let Some(else_stmts) = else_body {
            let else_label = self.fresh_label("branch_else");
            let else_bb = self.new_block(else_label, None, false);

            let term = Self::make_branch_term(*op, lhs_ty, lhs_v, rhs_v, prob, then_bb, else_bb, span)?;
            self.terminate(term);

            // Lower `then` arm.
            self.cur_block = then_bb;
            self.push_scope();
            self.lower_stmts(then_body)?;
            self.pop_scope();
            let then_end = self.cur_block;
            let then_falls = !self.is_terminated();

            // Lower `else` arm.
            self.cur_block = else_bb;
            self.push_scope();
            self.lower_stmts(else_stmts)?;
            self.pop_scope();
            let else_end = self.cur_block;
            let else_falls = !self.is_terminated();

            if then_falls || else_falls {
                let merge_label = self.fresh_label("branch_merge");
                let merge_bb = self.new_block(merge_label, None, false);
                if then_falls {
                    self.cur_block = then_end;
                    self.terminate(Terminator::Jump(merge_bb));
                }
                if else_falls {
                    self.cur_block = else_end;
                    self.terminate(Terminator::Jump(merge_bb));
                }
                self.cur_block = merge_bb;
            }
        } else {
            let merge_label = self.fresh_label("branch_merge");
            let merge_bb = self.new_block(merge_label, None, false);

            let term =
                Self::make_branch_term(*op, lhs_ty, lhs_v, rhs_v, prob, then_bb, merge_bb, span)?;
            self.terminate(term);

            self.cur_block = then_bb;
            self.push_scope();
            self.lower_stmts(then_body)?;
            self.pop_scope();
            if !self.is_terminated() {
                self.terminate(Terminator::Jump(merge_bb));
            }
            self.cur_block = merge_bb;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn make_branch_term(
        op: CmpOp,
        ty: Type,
        lhs: VReg,
        rhs: VReg,
        prob_taken: f32,
        taken: BlockId,
        not_taken: BlockId,
        span: Span,
    ) -> Result<Terminator, String> {
        match ty {
            Type::I64 | Type::U64 => Ok(Terminator::BranchI64 {
                op,
                lhs,
                rhs,
                prob_taken,
                taken,
                not_taken,
            }),
            Type::F32 => Ok(Terminator::BranchF32 {
                op,
                lhs,
                rhs,
                prob_taken,
                taken,
                not_taken,
            }),
            _ => Err(format!(
                "{span}: unsupported type {ty} in branch comparison (expected i64, u64, or f32)"
            )),
        }
    }

    fn lower_call_stmt(&mut self, name: &str, args: &[Expr], span: Span) -> Result<(), String> {
        match name {
            "store_f32" => {
                self.check_arity(name, args, 3, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrF32), true, span)?;
                let val = self.lower_expr(&args[2])?;
                self.expect_type(val, Type::F32, args[2].span(), "store_f32 value")?;
                self.emit(Inst::StoreF32 {
                    base,
                    index,
                    scale,
                    disp,
                    val,
                });
                Ok(())
            }
            "store_i64" => {
                self.check_arity(name, args, 3, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrI64), true, span)?;
                let val = self.lower_expr(&args[2])?;
                self.expect_type(val, Type::I64, args[2].span(), "store_i64 value")?;
                self.emit(Inst::StoreI64 {
                    base,
                    index,
                    scale,
                    disp,
                    val,
                });
                Ok(())
            }
            "store_i32" => {
                self.check_arity(name, args, 3, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrI32), true, span)?;
                let val = self.lower_expr(&args[2])?;
                self.expect_type(val, Type::I64, args[2].span(), "store_i32 value")?;
                self.emit(Inst::StoreI32 {
                    base,
                    index,
                    scale,
                    disp,
                    val,
                });
                Ok(())
            }
            "store_u8" => {
                self.check_arity(name, args, 3, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrU8), true, span)?;
                let val = self.lower_expr(&args[2])?;
                self.expect_type(val, Type::I64, args[2].span(), "store_u8 value")?;
                self.emit(Inst::StoreU8 {
                    base,
                    index,
                    scale,
                    disp,
                    val,
                });
                Ok(())
            }
            "store8" | "store8_aligned" => {
                self.check_arity(name, args, 3, span)?;
                let aligned = name == "store8_aligned";
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrF32), true, span)?;
                let val = self.lower_expr(&args[2])?;
                self.expect_type(val, Type::Vec8F, args[2].span(), name)?;
                self.emit(Inst::Store8 {
                    base,
                    index,
                    scale,
                    disp,
                    val,
                    aligned,
                });
                Ok(())
            }
            "store8_i32" | "store8_i32_aligned" => {
                self.check_arity(name, args, 3, span)?;
                let aligned = name == "store8_i32_aligned";
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrI32), true, span)?;
                let val = self.lower_expr(&args[2])?;
                self.expect_type(val, Type::Vec8I32, args[2].span(), name)?;
                self.emit(Inst::Store8I32 {
                    base,
                    index,
                    scale,
                    disp,
                    val,
                    aligned,
                });
                Ok(())
            }
            "store8_stream" => {
                self.check_arity(name, args, 3, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrF32), true, span)?;
                let val = self.lower_expr(&args[2])?;
                self.expect_type(val, Type::Vec8F, args[2].span(), "store8_stream value")?;
                self.emit(Inst::Store8Stream {
                    base,
                    index,
                    scale,
                    disp,
                    val,
                });
                Ok(())
            }
            "sfence" => {
                self.check_arity(name, args, 0, span)?;
                self.emit(Inst::Sfence);
                Ok(())
            }
            "prefetch_l1" | "prefetch_l2" | "prefetch_nta" => {
                self.check_arity(name, args, 2, span)?;
                let level = match name {
                    "prefetch_l1" => PrefetchLevel::L1,
                    "prefetch_l2" => PrefetchLevel::L2,
                    _ => PrefetchLevel::Nta,
                };
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], None, false, span)?;
                self.emit(Inst::Prefetch {
                    level,
                    base,
                    index,
                    scale,
                    disp,
                });
                Ok(())
            }
            _ => Err(format!("{span}: unknown void statement call '{name}'")),
        }
    }

    // --- Memory Addressing Mode Folding ---

    /// Splits an element-index expression into `(optional dynamic expr, constant element offset)`.
    /// This folds expressions like `i + k * 8` directly into `[base + i*scale + disp]`
    /// with zero extra `add` instructions.
    fn split_index_offset(&self, expr: &Expr) -> (Option<Expr>, i64) {
        if let Some(c) = self.try_eval_const_i64(expr) {
            return (None, c);
        }
        if let Expr::Binary { op, lhs, rhs, .. } = expr {
            match op {
                BinOp::Add => {
                    if let Some(c) = self.try_eval_const_i64(rhs) {
                        let (dyn_lhs, c_lhs) = self.split_index_offset(lhs);
                        return (dyn_lhs, c_lhs.wrapping_add(c));
                    }
                    if let Some(c) = self.try_eval_const_i64(lhs) {
                        let (dyn_rhs, c_rhs) = self.split_index_offset(rhs);
                        return (dyn_rhs, c_rhs.wrapping_add(c));
                    }
                }
                BinOp::Sub => {
                    if let Some(c) = self.try_eval_const_i64(rhs) {
                        let (dyn_lhs, c_lhs) = self.split_index_offset(lhs);
                        return (dyn_lhs, c_lhs.wrapping_sub(c));
                    }
                }
                _ => {}
            }
        }
        (Some(expr.clone()), 0)
    }

    fn lower_mem_addr(
        &mut self,
        ptr_expr: &Expr,
        idx_expr: &Expr,
        expected_ptr_ty: Option<Type>,
        is_write: bool,
        span: Span,
    ) -> Result<(VReg, Option<VReg>, u8, i32), String> {
        let base = self.lower_expr(ptr_expr)?;
        let ptr_ty = self.vreg_ty(base);

        if let Some(expected) = expected_ptr_ty {
            if ptr_ty != expected {
                return Err(format!(
                    "{span}: pointer type mismatch: expected {expected}, got {ptr_ty}"
                ));
            }
        }

        let Some(elem_scale) = ptr_ty.ptr_elem_scale() else {
            return Err(format!(
                "{span}: expected pointer type (ptr<f32>, ptr<i64>, ptr<i32>, ptr<u8>, or ptr<f16>), got {ptr_ty}"
            ));
        };

        if is_write && self.readonly_ptrs.contains(&base) {
            return Err(format!(
                "{span}: cannot store to read-only pointer ({base})"
            ));
        }

        let (dyn_idx, elem_offset) = self.split_index_offset(idx_expr);
        let byte_disp = elem_offset
            .checked_mul(elem_scale as i64)
            .and_then(|d| i32::try_from(d).ok())
            .ok_or_else(|| {
                format!(
                    "{span}: memory displacement {} bytes overflows i32",
                    elem_offset.saturating_mul(elem_scale as i64)
                )
            })?;

        let index = match dyn_idx {
            Some(e) => {
                let v = self.lower_expr(&e)?;
                self.expect_int_type(v, e.span(), "memory index")?;
                Some(v)
            }
            None => None,
        };

        Ok((base, index, elem_scale, byte_disp))
    }

    // --- Expressions ---

    fn lower_expr(&mut self, expr: &Expr) -> Result<VReg, String> {
        // Fold pure compile-time integer expressions first.
        if let Some(c) = self.try_eval_const_i64(expr) {
            let dst = self.alloc_vreg(Type::I64);
            self.emit(Inst::ConstI64 { dst, val: c });
            return Ok(dst);
        }

        match expr {
            Expr::Int(val, _) => {
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::ConstI64 { dst, val: *val });
                Ok(dst)
            }
            Expr::Float(val, _) => {
                let dst = self.alloc_vreg(Type::F32);
                self.emit(Inst::ConstF32 { dst, val: *val });
                Ok(dst)
            }
            Expr::Var(name, span) => match self.lookup(name).cloned() {
                Some(Binding::Val(v)) | Some(Binding::MutVar(v)) => Ok(v),
                Some(Binding::ConstI64(c)) => {
                    let dst = self.alloc_vreg(Type::I64);
                    self.emit(Inst::ConstI64 { dst, val: c });
                    Ok(dst)
                }
                Some(Binding::VarArray(_)) => {
                    Err(format!("{span}: array '{name}' must be indexed"))
                }
                None => Err(format!("{span}: undefined variable '{name}'")),
            },
            Expr::Index { name, index, span } => match self.lookup(name).cloned() {
                Some(Binding::VarArray(slots)) => {
                    let idx = self.eval_const_i64(index, "array index")?;
                    if idx < 0 || (idx as usize) >= slots.len() {
                        return Err(format!(
                            "{span}: index {idx} out of bounds for '{name}[{}]'",
                            slots.len()
                        ));
                    }
                    Ok(slots[idx as usize])
                }
                Some(_) => Err(format!("{span}: '{name}' is not an array")),
                None => Err(format!("{span}: undefined variable '{name}'")),
            },
            Expr::Neg(inner, span) => {
                if let Expr::Float(f, _) = inner.as_ref() {
                    let dst = self.alloc_vreg(Type::F32);
                    self.emit(Inst::ConstF32 { dst, val: -*f });
                    return Ok(dst);
                }
                let v = self.lower_expr(inner)?;
                let ty = self.vreg_ty(v);
                match ty {
                    Type::I64 => {
                        let zero = self.alloc_vreg(Type::I64);
                        self.emit(Inst::ConstI64 { dst: zero, val: 0 });
                        let dst = self.alloc_vreg(Type::I64);
                        self.emit(Inst::SubI64 { dst, a: zero, b: v });
                        Ok(dst)
                    }
                    Type::F32 => {
                        let zero = self.alloc_vreg(Type::F32);
                        self.emit(Inst::ConstF32 {
                            dst: zero,
                            val: 0.0,
                        });
                        let dst = self.alloc_vreg(Type::F32);
                        self.emit(Inst::SubF32 { dst, a: zero, b: v });
                        Ok(dst)
                    }
                    Type::Vec8F => {
                        let zero = self.alloc_vreg(Type::Vec8F);
                        self.emit(Inst::Zero8 { dst: zero });
                        let dst = self.alloc_vreg(Type::Vec8F);
                        self.emit(Inst::VSub8 { dst, a: zero, b: v });
                        Ok(dst)
                    }
                    Type::Vec8I32 => {
                        let zero = self.alloc_vreg(Type::Vec8I32);
                        self.emit(Inst::Zero8I32 { dst: zero });
                        let dst = self.alloc_vreg(Type::Vec8I32);
                        self.emit(Inst::VSub8I32 { dst, a: zero, b: v });
                        Ok(dst)
                    }
                    _ => Err(format!("{span}: cannot negate value of type {ty}")),
                }
            }
            Expr::Binary { op, lhs, rhs, span } => self.lower_binary(*op, lhs, rhs, *span),
            Expr::Cmp { span, .. } => Err(format!(
                "{span}: comparison expression is only valid inside branch() or select()"
            )),
            Expr::Call { name, args, span } => self.lower_call_expr(name, args, *span),
            Expr::TargetProp { prop, span } => {
                let v = self.eval_target_prop(prop, *span)?;
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::ConstI64 { dst, val: v });
                Ok(dst)
            }
            Expr::TargetCall {
                method,
                elem_ty,
                pos_args,
                kw_args,
                span,
            } => {
                let (v, _) = self.eval_target_call(
                    method,
                    elem_ty.as_deref(),
                    pos_args,
                    kw_args,
                    *span,
                )?;
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::ConstI64 { dst, val: v });
                Ok(dst)
            }
        }
    }

    fn lower_binary(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr, span: Span) -> Result<VReg, String> {
        // Special-case immediate shifts, immediate add, and immediate bitwise AND for compact IR.
        if matches!(op, BinOp::Shl | BinOp::Shr) {
            let a = self.lower_expr(lhs)?;
            self.expect_int_type(a, lhs.span(), "shift operand")?;
            let shift = self.eval_const_i64(rhs, "shift amount")?;
            if !(0..64).contains(&shift) {
                return Err(format!("{span}: shift amount {shift} out of range 0..64"));
            }
            let dst = self.alloc_vreg(self.vreg_ty(a));
            let inst = if op == BinOp::Shl {
                Inst::ShlI64 {
                    dst,
                    a,
                    imm: shift as u8,
                }
            } else {
                Inst::ShrI64 {
                    dst,
                    a,
                    imm: shift as u8,
                }
            };
            self.emit(inst);
            return Ok(dst);
        }

        if op == BinOp::Add {
            if let Some(c) = self.try_eval_const_i64(rhs).and_then(|v| i32::try_from(v).ok()) {
                let a = self.lower_expr(lhs)?;
                if matches!(self.vreg_ty(a), Type::I64 | Type::U64) {
                    let dst = self.alloc_vreg(self.vreg_ty(a));
                    self.emit(Inst::AddImmI64 { dst, a, imm: c });
                    return Ok(dst);
                }
            }
        }

        if op == BinOp::BitAnd {
            if let Some(c) = self.try_eval_const_i64(rhs).and_then(|v| i32::try_from(v).ok()) {
                let a = self.lower_expr(lhs)?;
                if matches!(self.vreg_ty(a), Type::I64 | Type::U64) {
                    let dst = self.alloc_vreg(self.vreg_ty(a));
                    self.emit(Inst::AndImmI64 { dst, a, imm: c });
                    return Ok(dst);
                }
            }
        }

        let a = self.lower_expr(lhs)?;
        let b = self.lower_expr(rhs)?;
        let ty_a = self.vreg_ty(a);
        let ty_b = self.vreg_ty(b);
        if ty_a != ty_b {
            return Err(format!(
                "{span}: binary operator type mismatch: {ty_a} vs {ty_b}"
            ));
        }

        let dst = self.alloc_vreg(ty_a);
        let inst = match (ty_a, op) {
            (Type::I64 | Type::U64, BinOp::Add) => Inst::AddI64 { dst, a, b },
            (Type::I64 | Type::U64, BinOp::Sub) => Inst::SubI64 { dst, a, b },
            (Type::I64 | Type::U64, BinOp::Mul) => Inst::MulI64 { dst, a, b },
            (Type::I64 | Type::U64, BinOp::BitAnd) => Inst::AndI64 { dst, a, b },
            (Type::I64 | Type::U64, BinOp::BitOr) => Inst::OrI64 { dst, a, b },
            (Type::I64 | Type::U64, BinOp::BitXor) => Inst::XorI64 { dst, a, b },
            (Type::F32, BinOp::Add) => Inst::AddF32 { dst, a, b },
            (Type::F32, BinOp::Sub) => Inst::SubF32 { dst, a, b },
            (Type::F32, BinOp::Mul) => Inst::MulF32 { dst, a, b },
            (Type::Vec8F, BinOp::Add) => Inst::VAdd8 { dst, a, b },
            (Type::Vec8F, BinOp::Sub) => Inst::VSub8 { dst, a, b },
            (Type::Vec8F, BinOp::Mul) => Inst::VMul8 { dst, a, b },
            (Type::Vec8I32, BinOp::Add) => Inst::VAdd8I32 { dst, a, b },
            (Type::Vec8I32, BinOp::Sub) => Inst::VSub8I32 { dst, a, b },
            (Type::Vec8I32, BinOp::Mul) => Inst::VMul8I32 { dst, a, b },
            _ => {
                return Err(format!(
                    "{span}: operator {:?} not supported for type {ty_a}",
                    op
                ));
            }
        };
        self.emit(inst);
        Ok(dst)
    }

    fn lower_call_expr(&mut self, name: &str, args: &[Expr], span: Span) -> Result<VReg, String> {
        match name {
            "zero8" => {
                self.check_arity(name, args, 0, span)?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::Zero8 { dst });
                Ok(dst)
            }
            "zero8_i32" => {
                self.check_arity(name, args, 0, span)?;
                let dst = self.alloc_vreg(Type::Vec8I32);
                self.emit(Inst::Zero8I32 { dst });
                Ok(dst)
            }
            "splat8" => {
                self.check_arity(name, args, 1, span)?;
                let scalar = self.lower_expr(&args[0])?;
                self.expect_type(scalar, Type::F32, args[0].span(), "splat8 argument")?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::Splat8 { dst, scalar });
                Ok(dst)
            }
            "splat8_i32" => {
                self.check_arity(name, args, 1, span)?;
                let scalar = self.lower_expr(&args[0])?;
                self.expect_int_type(scalar, args[0].span(), "splat8_i32 argument")?;
                let dst = self.alloc_vreg(Type::Vec8I32);
                self.emit(Inst::Splat8I32 { dst, scalar });
                Ok(dst)
            }
            "sar" => {
                self.check_arity(name, args, 2, span)?;
                let a = self.lower_expr(&args[0])?;
                self.expect_int_type(a, args[0].span(), "sar operand")?;
                let shift = self.eval_const_i64(&args[1], "sar shift amount")?;
                if !(0..64).contains(&shift) {
                    return Err(format!("{span}: shift amount {shift} out of range 0..64"));
                }
                let dst = self.alloc_vreg(self.vreg_ty(a));
                self.emit(Inst::SarI64 {
                    dst,
                    a,
                    imm: shift as u8,
                });
                Ok(dst)
            }
            "popcnt" => {
                self.check_arity(name, args, 1, span)?;
                let a = self.lower_expr(&args[0])?;
                self.expect_int_type(a, args[0].span(), "popcnt argument")?;
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::PopcntI64 { dst, a });
                Ok(dst)
            }
            "tzcnt" => {
                self.check_arity(name, args, 1, span)?;
                let a = self.lower_expr(&args[0])?;
                self.expect_int_type(a, args[0].span(), "tzcnt argument")?;
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::TzcntI64 { dst, a });
                Ok(dst)
            }
            "i64_to_f32" => {
                self.check_arity(name, args, 1, span)?;
                let a = self.lower_expr(&args[0])?;
                self.expect_int_type(a, args[0].span(), "i64_to_f32 argument")?;
                let dst = self.alloc_vreg(Type::F32);
                self.emit(Inst::I64ToF32 { dst, a });
                Ok(dst)
            }
            "load_f32" => {
                self.check_arity(name, args, 2, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrF32), false, span)?;
                let dst = self.alloc_vreg(Type::F32);
                self.emit(Inst::LoadF32 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                });
                Ok(dst)
            }
            "load_i64" => {
                self.check_arity(name, args, 2, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrI64), false, span)?;
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::LoadI64 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                });
                Ok(dst)
            }
            "load_i32" => {
                self.check_arity(name, args, 2, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrI32), false, span)?;
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::LoadI32 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                });
                Ok(dst)
            }
            "load_u8" => {
                self.check_arity(name, args, 2, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrU8), false, span)?;
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::LoadU8 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                });
                Ok(dst)
            }
            "load_f16" => {
                self.check_arity(name, args, 2, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrF16), false, span)?;
                let dst = self.alloc_vreg(Type::F32);
                self.emit(Inst::LoadF16 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                });
                Ok(dst)
            }
            "load8" | "load8_aligned" => {
                self.check_arity(name, args, 2, span)?;
                let aligned = name == "load8_aligned";
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrF32), false, span)?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::Load8 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                    aligned,
                });
                Ok(dst)
            }
            "load8_f16" => {
                self.check_arity(name, args, 2, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrF16), false, span)?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::Load8F16ToF32 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                });
                Ok(dst)
            }
            "load8_i32" | "load8_i32_aligned" => {
                self.check_arity(name, args, 2, span)?;
                let aligned = name == "load8_i32_aligned";
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrI32), false, span)?;
                let dst = self.alloc_vreg(Type::Vec8I32);
                self.emit(Inst::Load8I32 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                    aligned,
                });
                Ok(dst)
            }
            "load8_u8" => {
                self.check_arity(name, args, 2, span)?;
                let (base, index, scale, disp) =
                    self.lower_mem_addr(&args[0], &args[1], Some(Type::PtrU8), false, span)?;
                let dst = self.alloc_vreg(Type::Vec8I32);
                self.emit(Inst::Load8U8ToI32 {
                    dst,
                    base,
                    index,
                    scale,
                    disp,
                });
                Ok(dst)
            }
            "fma" => {
                self.check_arity(name, args, 3, span)?;
                let a = self.lower_expr(&args[0])?;
                let b = self.lower_expr(&args[1])?;
                let c = self.lower_expr(&args[2])?;
                let ty = self.vreg_ty(a);
                if self.vreg_ty(b) != ty || self.vreg_ty(c) != ty {
                    return Err(format!(
                        "{span}: fma() operand type mismatch: ({}, {}, {})",
                        ty,
                        self.vreg_ty(b),
                        self.vreg_ty(c)
                    ));
                }
                match ty {
                    Type::F32 => {
                        let dst = self.alloc_vreg(Type::F32);
                        self.emit(Inst::FmaF32 { dst, a, b, c });
                        Ok(dst)
                    }
                    Type::Vec8F => {
                        let dst = self.alloc_vreg(Type::Vec8F);
                        self.emit(Inst::VFma8 { dst, a, b, c });
                        Ok(dst)
                    }
                    _ => Err(format!(
                        "{span}: fma() requires f32 or vec8f operands, got {ty}"
                    )),
                }
            }
            "vmax8" | "vmin8" => {
                self.check_arity(name, args, 2, span)?;
                let a = self.lower_expr(&args[0])?;
                let b = self.lower_expr(&args[1])?;
                self.expect_type(a, Type::Vec8F, args[0].span(), name)?;
                self.expect_type(b, Type::Vec8F, args[1].span(), name)?;
                let dst = self.alloc_vreg(Type::Vec8F);
                if name == "vmax8" {
                    self.emit(Inst::VMax8 { dst, a, b });
                } else {
                    self.emit(Inst::VMin8 { dst, a, b });
                }
                Ok(dst)
            }
            "vmax8_i32" | "vmin8_i32" => {
                self.check_arity(name, args, 2, span)?;
                let a = self.lower_expr(&args[0])?;
                let b = self.lower_expr(&args[1])?;
                self.expect_type(a, Type::Vec8I32, args[0].span(), name)?;
                self.expect_type(b, Type::Vec8I32, args[1].span(), name)?;
                let dst = self.alloc_vreg(Type::Vec8I32);
                if name == "vmax8_i32" {
                    self.emit(Inst::VMax8I32 { dst, a, b });
                } else {
                    self.emit(Inst::VMin8I32 { dst, a, b });
                }
                Ok(dst)
            }
            "vsqrt8" => {
                self.check_arity(name, args, 1, span)?;
                let a = self.lower_expr(&args[0])?;
                self.expect_type(a, Type::Vec8F, args[0].span(), "vsqrt8 argument")?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::VSqrt8 { dst, a });
                Ok(dst)
            }
            "vrsqrt8" => {
                self.check_arity(name, args, 1, span)?;
                let a = self.lower_expr(&args[0])?;
                self.expect_type(a, Type::Vec8F, args[0].span(), "vrsqrt8 argument")?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::VRsqrt8 { dst, a });
                Ok(dst)
            }
            "vperm8" => {
                self.check_arity(name, args, 2, span)?;
                let indices = self.lower_expr(&args[0])?;
                let src = self.lower_expr(&args[1])?;
                self.expect_type(indices, Type::Vec8I32, args[0].span(), "vperm8 indices")?;
                self.expect_type(src, Type::Vec8F, args[1].span(), "vperm8 src")?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::VPerm8 { dst, indices, src });
                Ok(dst)
            }
            "vcvt_i32_to_f32" => {
                self.check_arity(name, args, 1, span)?;
                let src = self.lower_expr(&args[0])?;
                self.expect_type(src, Type::Vec8I32, args[0].span(), "vcvt_i32_to_f32 argument")?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::VCvtI32ToF32 { dst, src });
                Ok(dst)
            }
            "vcmpgt8" | "vcmplt8" | "vcmpge8" | "vcmple8" | "vcmpeq8" | "vcmpne8" => {
                self.check_arity(name, args, 2, span)?;
                let op = match name {
                    "vcmpgt8" => CmpOp::Gt,
                    "vcmplt8" => CmpOp::Lt,
                    "vcmpge8" => CmpOp::Ge,
                    "vcmple8" => CmpOp::Le,
                    "vcmpeq8" => CmpOp::Eq,
                    _ => CmpOp::Ne,
                };
                let a = self.lower_expr(&args[0])?;
                let b = self.lower_expr(&args[1])?;
                self.expect_type(a, Type::Vec8F, args[0].span(), name)?;
                self.expect_type(b, Type::Vec8F, args[1].span(), name)?;
                let dst = self.alloc_vreg(Type::Mask8);
                self.emit(Inst::VCmp8 { dst, op, a, b });
                Ok(dst)
            }
            "vselect8" => {
                self.check_arity(name, args, 3, span)?;
                let mask = self.lower_expr(&args[0])?;
                let if_true = self.lower_expr(&args[1])?;
                let if_false = self.lower_expr(&args[2])?;
                self.expect_type(mask, Type::Mask8, args[0].span(), "vselect8 mask")?;
                self.expect_type(if_true, Type::Vec8F, args[1].span(), "vselect8 if_true")?;
                self.expect_type(if_false, Type::Vec8F, args[2].span(), "vselect8 if_false")?;
                let dst = self.alloc_vreg(Type::Vec8F);
                self.emit(Inst::VSelect8 {
                    dst,
                    mask,
                    if_true,
                    if_false,
                });
                Ok(dst)
            }
            "vreduce_add8" => {
                self.check_arity(name, args, 1, span)?;
                let src = self.lower_expr(&args[0])?;
                self.expect_type(src, Type::Vec8F, args[0].span(), "vreduce_add8 argument")?;
                let dst = self.alloc_vreg(Type::F32);
                self.emit(Inst::VReduceAdd8 { dst, src });
                Ok(dst)
            }
            "vreduce_add8_i32" => {
                self.check_arity(name, args, 1, span)?;
                let src = self.lower_expr(&args[0])?;
                self.expect_type(
                    src,
                    Type::Vec8I32,
                    args[0].span(),
                    "vreduce_add8_i32 argument",
                )?;
                let dst = self.alloc_vreg(Type::I64);
                self.emit(Inst::VReduceAdd8I32 { dst, src });
                Ok(dst)
            }
            "select" => {
                self.check_arity(name, args, 3, span)?;
                let Expr::Cmp { op, lhs, rhs, .. } = &args[0] else {
                    return Err(format!(
                        "{}: select() first argument must be a comparison (e.g. a > b)",
                        args[0].span()
                    ));
                };
                let lhs_v = self.lower_expr(lhs)?;
                let rhs_v = self.lower_expr(rhs)?;
                let if_true = self.lower_expr(&args[1])?;
                let if_false = self.lower_expr(&args[2])?;

                let cmp_ty = self.vreg_ty(lhs_v);
                if self.vreg_ty(rhs_v) != cmp_ty {
                    return Err(format!(
                        "{span}: select() comparison operand mismatch: {cmp_ty} vs {}",
                        self.vreg_ty(rhs_v)
                    ));
                }
                let val_ty = self.vreg_ty(if_true);
                if self.vreg_ty(if_false) != val_ty {
                    return Err(format!(
                        "{span}: select() value type mismatch: {val_ty} vs {}",
                        self.vreg_ty(if_false)
                    ));
                }

                match (cmp_ty, val_ty) {
                    (Type::I64 | Type::U64, Type::I64 | Type::U64) => {
                        let dst = self.alloc_vreg(val_ty);
                        self.emit(Inst::SelectI64 {
                            dst,
                            op: *op,
                            lhs: lhs_v,
                            rhs: rhs_v,
                            if_true,
                            if_false,
                        });
                        Ok(dst)
                    }
                    (Type::F32, Type::F32) => {
                        let dst = self.alloc_vreg(Type::F32);
                        self.emit(Inst::SelectF32 {
                            dst,
                            op: *op,
                            lhs: lhs_v,
                            rhs: rhs_v,
                            if_true,
                            if_false,
                        });
                        Ok(dst)
                    }
                    _ => Err(format!(
                        "{span}: select() requires matching i64 or f32 comparison and value types, got cmp={cmp_ty}, val={val_ty}"
                    )),
                }
            }
            _ => Err(format!("{span}: unknown built-in function '{name}'")),
        }
    }

    fn check_arity(
        &self,
        name: &str,
        args: &[Expr],
        expected: usize,
        span: Span,
    ) -> Result<(), String> {
        if args.len() != expected {
            Err(format!(
                "{span}: '{name}' expects {expected} argument(s), got {}",
                args.len()
            ))
        } else {
            Ok(())
        }
    }

    fn expect_type(&self, v: VReg, expected: Type, span: Span, ctx: &str) -> Result<(), String> {
        let actual = self.vreg_ty(v);
        if actual != expected {
            Err(format!(
                "{span}: type mismatch for {ctx}: expected {expected}, got {actual}"
            ))
        } else {
            Ok(())
        }
    }

    fn expect_int_type(&self, v: VReg, span: Span, ctx: &str) -> Result<(), String> {
        let actual = self.vreg_ty(v);
        if !matches!(actual, Type::I64 | Type::U64) {
            Err(format!(
                "{span}: expected integer type for {ctx}, got {actual}"
            ))
        } else {
            Ok(())
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_dot_filtered_with_unroll_acc_and_addr_folding() {
        let src = r#"
            // Filtered dot product with 4-way unrolled AVX2 accumulators
            @target(zen3)
            @max_live_vec(14)
            @max_live_gpr(12)
            kernel dot_filtered_opt(
                a: ro ptr<f32, align=64>,
                b: ro ptr<f32, align=64>,
                n: i64,
                thresh: f32,
            ) -> f32 {
                let vthresh = splat8(thresh);
                let vzero = zero8();
                var acc[4]: vec8f = zero8();
                let n_vec = n - 31;

                loop i in 0..n_vec step 32 align=32 {
                    prefetch_l1(a, i + 64);
                    prefetch_l1(b, i + 64);
                    unroll k in 0..4 {
                        let va = load8(a, i + k * 8);
                        let vb = load8(b, i + k * 8);
                        let mask = vcmpgt8(va, vthresh);
                        let prod = vselect8(mask, va * vb, vzero);
                        acc[k] = acc[k] + prod;
                    }
                }

                let sum01 = acc[0] + acc[1];
                let sum23 = acc[2] + acc[3];
                let total = vreduce_add8(sum01 + sum23);
                return total;
            }
        "#;

        let module = parse_module(src).expect("dot_filtered_opt should parse");
        assert_eq!(module.kernels.len(), 1);
        let k = &module.kernels[0];

        assert_eq!(k.name, "dot_filtered_opt");
        assert_eq!(k.target, "zen3");
        assert_eq!(k.budget.max_live_vec, Some(14));
        assert_eq!(k.budget.max_live_gpr, Some(12));
        assert_eq!(k.ret_ty, Type::F32);
        assert_eq!(k.params.len(), 4);
        assert_eq!(k.params[0].access, Some(RegionAccess::ReadOnly));
        assert_eq!(k.params[0].align, Some(64));

        // Bottom-tested loop layout: entry -> loop_body (align=32, is_loop_body=true) -> loop_exit
        assert_eq!(k.blocks.len(), 3);
        let entry = &k.blocks[0];
        let body = &k.blocks[1];
        let exit = &k.blocks[2];

        assert!(!entry.is_loop_body);
        assert!(body.is_loop_body);
        assert_eq!(body.align, Some(32));
        assert!(!exit.is_loop_body);

        // Verify pre-header guard branches into body or exit
        match entry.term {
            Terminator::BranchI64 {
                op: CmpOp::Lt,
                taken,
                not_taken,
                ..
            } => {
                assert_eq!(taken, body.id);
                assert_eq!(not_taken, exit.id);
            }
            ref other => panic!("expected pre-header BranchI64, got {other:?}"),
        }

        // Verify bottom-tested backedge from body to body
        match body.term {
            Terminator::BranchI64 {
                op: CmpOp::Lt,
                taken,
                not_taken,
                ..
            } => {
                assert_eq!(taken, body.id);
                assert_eq!(not_taken, exit.id);
            }
            ref other => panic!("expected loop backedge BranchI64, got {other:?}"),
        }

        // Verify unroll folded `i + k * 8` into displacements 0, 32, 64, 96 with no extra AddI64!
        let load_disps: Vec<i32> = body
            .insts
            .iter()
            .filter_map(|inst| match *inst {
                Inst::Load8 {
                    index: Some(_),
                    scale: 4,
                    disp,
                    ..
                } => Some(disp),
                _ => None,
            })
            .collect();
        assert_eq!(load_disps, vec![0, 0, 32, 32, 64, 64, 96, 96]);

        // Verify prefetch folded `i + 64` -> disp = 256
        let prefetch_disps: Vec<i32> = body
            .insts
            .iter()
            .filter_map(|inst| match *inst {
                Inst::Prefetch {
                    level: PrefetchLevel::L1,
                    index: Some(_),
                    scale: 4,
                    disp,
                    ..
                } => Some(disp),
                _ => None,
            })
            .collect();
        assert_eq!(prefetch_disps, vec![256, 256]);

        // Verify no stray AddI64 was emitted for address computation inside the loop body
        assert!(!body.insts.iter().any(|i| matches!(i, Inst::AddI64 { .. })));

        // Verify induction variable increment uses AddImmI64 by 32
        assert!(body
            .insts
            .iter()
            .any(|i| matches!(i, Inst::AddImmI64 { imm: 32, .. })));

        // Verify exit block ends with Return(Some(_))
        assert!(matches!(exit.term, Terminator::Return(Some(_))));
    }

    #[test]
    fn parses_branch_and_select_and_rw_disjoint_stores() {
        let src = r#"
            kernel saxpy_clamped(
                x: ro ptr<f32, align=32>,
                y: rw ptr<f32, align=32> disjoint(x),
                n: i64,
                alpha: f32,
                limit: f32,
            ) {
                branch(n > 0, prob=0.95) {
                    loop i in 0..n {
                        let vx = load_f32(x, i);
                        let vy = load_f32(y, i);
                        let res = fma(alpha, vx, vy);
                        let clamped = select(res > limit, limit, res);
                        store_f32(y, i, clamped);
                    }
                } else {
                    return;
                }
            }
        "#;

        let module = parse_module(src).expect("saxpy_clamped should parse");
        let k = &module.kernels[0];
        assert_eq!(k.ret_ty, Type::Void);
        assert_eq!(k.params[1].access, Some(RegionAccess::ReadWrite));
        assert_eq!(k.params[1].disjoint_from, vec!["x".to_string()]);

        // Entry block should have BranchI64 with prob 0.95
        match k.blocks[0].term {
            Terminator::BranchI64 {
                op: CmpOp::Gt,
                prob_taken,
                ..
            } => assert!((prob_taken - 0.95).abs() < 1e-6),
            ref other => panic!("expected BranchI64, got {other:?}"),
        }

        // Loop body should contain FmaF32, SelectF32, and StoreF32
        let loop_body = k
            .blocks
            .iter()
            .find(|b| b.is_loop_body)
            .expect("expected a loop body block");
        assert!(loop_body.insts.iter().any(|i| matches!(i, Inst::FmaF32 { .. })));
        assert!(loop_body
            .insts
            .iter()
            .any(|i| matches!(i, Inst::SelectF32 { op: CmpOp::Gt, .. })));
        assert!(loop_body
            .insts
            .iter()
            .any(|i| matches!(i, Inst::StoreF32 { scale: 4, disp: 0, .. })));
    }

    #[test]
    fn parses_select_i64_and_streaming_stores() {
        let src = r#"
            kernel copy_stream(
                src: ro ptr<f32>,
                dst: rw ptr<f32, align=32>,
                a: i64,
                b: i64,
            ) -> i64 {
                let v = load8_aligned(src, 0);
                store8_stream(dst, 0, v);
                let mx = select(a >= b, a, b);
                return mx << 1;
            }
        "#;

        let module = parse_module(src).expect("copy_stream should parse");
        let entry = &module.kernels[0].blocks[0];
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Load8 {
                index: None,
                disp: 0,
                aligned: true,
                ..
            }
        )));
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Store8Stream {
                index: None,
                disp: 0,
                ..
            }
        )));
        assert!(entry
            .insts
            .iter()
            .any(|i| matches!(i, Inst::SelectI64 { op: CmpOp::Ge, .. })));
        assert!(entry
            .insts
            .iter()
            .any(|i| matches!(i, Inst::ShlI64 { imm: 1, .. })));
    }

    #[test]
    fn rejects_store_to_readonly_pointer() {
        let src = r#"
            kernel bad_write(a: ro ptr<f32, align=64>) {
                let v = zero8();
                store8(a, 0, v);
            }
        "#;

        let err = parse_module(src).expect_err("writing to ro ptr must fail");
        assert!(
            err.contains("read-only"),
            "expected read-only error message, got: {err}"
        );
    }

    #[test]
    fn rejects_store_to_aliased_readonly_pointer() {
        let src = r#"
            kernel bad_alias_write(a: ro ptr<f32>) {
                var p = a;
                store_f32(p, 0, 1.0);
            }
        "#;

        let err = parse_module(src).expect_err("writing to aliased ro ptr must fail");
        assert!(
            err.contains("read-only"),
            "expected read-only error message, got: {err}"
        );
    }

    #[test]
    fn parses_spec_and_kernel_blocks_in_same_module() {
        let src = r#"
            spec sum_ref(a: ro ptr<f32>, n: i64) -> f32 {
                var acc: f32 = 0.0;
                loop i in 0..n {
                    acc = acc + load_f32(a, i);
                }
                return acc;
            }

            @target(zen3)
            @max_live_vec(8)
            kernel sum_ref(a: ro ptr<f32, align=32>, n: i64) -> f32 {
                var acc: f32 = 0.0;
                loop i in 0..n {
                    acc = acc + load_f32(a, i);
                }
                return acc;
            }
        "#;

        let module = parse_module(src).expect("spec + kernel module should parse");
        assert_eq!(module.specs.len(), 1);
        assert_eq!(module.kernels.len(), 1);
        assert_eq!(module.specs[0].name, "sum_ref");
        assert_eq!(module.kernels[0].name, "sum_ref");
        assert_eq!(module.kernels[0].budget.max_live_vec, Some(8));
    }

    #[test]
    fn parses_bitwise_tail_loop_and_sfence() {
        let src = r#"
            kernel tail_and_bits(
                src: ro ptr<f32, align=32>,
                dst: rw ptr<f32, align=32> disjoint(src),
                n: i64,
                mask_bits: i64,
            ) -> i64 {
                let n_vec = n & -32;
                loop i in 0..n_vec step 32 {
                    unroll k in 0..4 {
                        let v = load8_aligned(src, i + k * 8);
                        store8_stream(dst, i + k * 8, v);
                    }
                }
                sfence();
                loop j in n_vec..n {
                    let s = load_f32(src, j);
                    store_f32(dst, j, s);
                }
                let a = (mask_bits >> 2) | (mask_bits ^ n);
                let b = sar(a, 1);
                return popcnt(b) + tzcnt(b);
            }
        "#;

        let module = parse_module(src).expect("bitwise tail loop + sfence should parse");
        let k = &module.kernels[0];
        let all_insts: Vec<&Inst> = k.blocks.iter().flat_map(|b| b.insts.iter()).collect();
        assert!(all_insts
            .iter()
            .any(|i| matches!(i, Inst::AndImmI64 { imm: -32, .. })));
        assert!(all_insts.iter().any(|i| matches!(i, Inst::Sfence)));
        assert!(all_insts
            .iter()
            .any(|i| matches!(i, Inst::ShrI64 { imm: 2, .. })));
        assert!(all_insts.iter().any(|i| matches!(i, Inst::OrI64 { .. })));
        assert!(all_insts.iter().any(|i| matches!(i, Inst::XorI64 { .. })));
        assert!(all_insts
            .iter()
            .any(|i| matches!(i, Inst::SarI64 { imm: 1, .. })));
        assert!(all_insts.iter().any(|i| matches!(i, Inst::PopcntI64 { .. })));
        assert!(all_insts.iter().any(|i| matches!(i, Inst::TzcntI64 { .. })));
    }

    #[test]
    fn parses_f16_u8_and_vec8i32_ops() {
        let src = r#"
            kernel mixed_v02(
                hf: ro ptr<f16, align=16>,
                bytes: ro ptr<u8>,
                out_u8: rw ptr<u8> disjoint(bytes),
                ints: ro ptr<i32, align=32>,
                out_i32: rw ptr<i32, align=32> disjoint(ints),
                idx: i64,
            ) -> f32 {
                prefetch_l1(hf, idx + 16);
                prefetch_l2(bytes, idx + 64);
                prefetch_nta(ints, idx + 8);

                let vf = load8_f16(hf, idx);
                let s16 = load_f16(hf, idx + 1);
                let vroot = vsqrt8(vf) + vrsqrt8(vf);

                let vu = load8_u8(bytes, idx);
                let vi = load8_i32_aligned(ints, idx);
                let vsplat = splat8_i32(3);
                let vzero = zero8_i32();
                let vcalc = vmax8_i32(vmin8_i32((vu + vi) * vsplat - vzero, vi), vzero);
                store8_i32_aligned(out_i32, idx, vcalc);

                let vperm = vperm8(vcalc, vroot);
                let vflt = vcvt_i32_to_f32(vcalc) + vperm;

                let scalar_u8 = load_u8(bytes, idx);
                store_u8(out_u8, idx, scalar_u8);
                let scalar_i32 = load_i32(ints, idx);
                store_i32(out_i32, idx, scalar_i32);

                let isum = vreduce_add8_i32(vcalc);
                return vreduce_add8(vflt) + s16 + i64_to_f32(isum);
            }
        "#;

        let module = parse_module(src).expect("v0.2 f16/u8/vec8i32 kernel should parse");
        let entry = &module.kernels[0].blocks[0];

        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Prefetch {
                level: PrefetchLevel::L1,
                scale: 2,
                disp: 32,
                ..
            }
        )));
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Prefetch {
                level: PrefetchLevel::L2,
                scale: 1,
                disp: 64,
                ..
            }
        )));
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Prefetch {
                level: PrefetchLevel::Nta,
                scale: 4,
                disp: 32,
                ..
            }
        )));
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Load8F16ToF32 { scale: 2, disp: 0, .. }
        )));
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::LoadF16 { scale: 2, disp: 2, .. }
        )));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VSqrt8 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VRsqrt8 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Load8U8ToI32 { scale: 1, disp: 0, .. }
        )));
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Load8I32 { scale: 4, aligned: true, .. }
        )));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::Splat8I32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::Zero8I32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VAdd8I32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VMul8I32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VSub8I32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VMax8I32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VMin8I32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(
            i,
            Inst::Store8I32 { scale: 4, aligned: true, .. }
        )));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VPerm8 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VCvtI32ToF32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::LoadU8 { scale: 1, .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::StoreU8 { scale: 1, .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::LoadI32 { scale: 4, .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::StoreI32 { scale: 4, .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::VReduceAdd8I32 { .. })));
        assert!(entry.insts.iter().any(|i| matches!(i, Inst::I64ToF32 { .. })));
    }

    #[test]
    fn rejects_new_stores_to_readonly_pointers() {
        for (ty, body) in [
            ("ptr<i32>", "store_i32(p, 0, 1);"),
            ("ptr<u8>", "store_u8(p, 0, 1);"),
            ("ptr<i32>", "let v = zero8_i32(); store8_i32(p, 0, v);"),
        ] {
            let src = format!("kernel bad(p: ro {ty}) {{ {body} }}");
            let err = parse_module(&src).expect_err("writing to ro ptr must fail");
            assert!(
                err.contains("read-only"),
                "expected read-only error for {body}, got: {err}"
            );
        }
    }

    #[test]
    fn parses_const_and_target_auto_unroll_queries() {
        let src = r#"
            @target(zen3)
            @max_live_vec(14)
            @max_live_gpr(10)
            kernel dot_auto(
                a: ro ptr<f32, align=64>,
                b: ro ptr<f32, align=64>,
                n: i64,
                thresh: f32,
            ) -> f32 {
                const W = target.vec_lanes(f32);
                const U = target.auto_unroll(f32, chains=1, invariants=2);
                const STEP = U * W;
                let vthresh = splat8(thresh);
                let vzero = zero8();
                var acc[U]: vec8f = zero8();
                let n_vec = n & -STEP;

                loop i in 0..n_vec step STEP align=target.dsb_align {
                    unroll k in 0..U {
                        let va = load8(a, i + k * W);
                        let vb = load8(b, i + k * W);
                        let mask = vcmpgt8(va, vthresh);
                        let masked_a = vselect8(mask, va, vzero);
                        acc[k] = fma(masked_a, vb, acc[k]);
                    }
                }

                var vsum: vec8f = zero8();
                unroll k in 0..U {
                    vsum = vsum + acc[k];
                }
                return vreduce_add8(vsum);
            }
        "#;

        let module = parse_module(src).expect("dot_auto with target queries should parse");
        assert_eq!(module.kernels.len(), 1);
        let k = &module.kernels[0];

        // U should resolve to 8 on zen3 (ILP = 4*2 = 8, avail_regs = 14 - (2+3) = 9 >= 8)
        assert_eq!(k.resolved_unrolls.len(), 1);
        assert_eq!(k.resolved_unrolls[0].name, "U");
        assert_eq!(k.resolved_unrolls[0].factor, 8);
        assert!(!k.resolved_unrolls[0].reason.is_empty());

        // Loop body should have align = Some(32) from target.dsb_align and step = 64 (U * W)
        let body = k
            .blocks
            .iter()
            .find(|b| b.is_loop_body)
            .expect("expected a loop body block");
        assert_eq!(body.align, Some(32));
        assert!(body
            .insts
            .iter()
            .any(|i| matches!(i, Inst::AddImmI64 { imm: 64, .. })));

        // Unroll k in 0..8 should emit 8 pairs of Load8 with displacements 0, 32, ..., 224
        let load_disps: Vec<i32> = body
            .insts
            .iter()
            .filter_map(|inst| match *inst {
                Inst::Load8 {
                    index: Some(_),
                    scale: 4,
                    disp,
                    ..
                } => Some(disp),
                _ => None,
            })
            .collect();
        assert_eq!(
            load_disps,
            vec![0, 0, 32, 32, 64, 64, 96, 96, 128, 128, 160, 160, 192, 192, 224, 224]
        );
    }
}
