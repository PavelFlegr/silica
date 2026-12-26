#![allow(dead_code)]
//! Core Intermediate Representation (IR) for Silica.
//!
//! Silica IR is a typed, structured, microarchitecture-explicit SSA IR designed
//! for deterministic 1:1 lowering to x86-64 (scalar + AVX2/FMA) without hidden
//! mid-end heuristics.

use std::fmt;

/// Primitive scalar and SIMD vector types in Silica v0.1 (x86-64 AVX2/FMA).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Type {
    /// 64-bit signed integer (GPR)
    I64,
    /// 64-bit unsigned integer / byte offset (GPR)
    U64,
    /// 32-bit IEEE-754 float (low lane of XMM)
    F32,
    /// 64-bit memory pointer to `f32` elements (GPR)
    PtrF32,
    /// 64-bit memory pointer to `i64` elements (GPR)
    PtrI64,
    /// 256-bit AVX2 vector of 8 x f32 (YMM)
    Vec8F,
    /// 256-bit AVX2 lane mask of 8 x 32-bit lane masks (YMM, high bit per lane)
    Mask8,
    /// Unit / void (for stores, prefetches, control flow)
    Void,
}

impl Type {
    pub fn is_gpr(self) -> bool {
        matches!(self, Type::I64 | Type::U64 | Type::PtrF32 | Type::PtrI64)
    }

    pub fn is_vec(self) -> bool {
        matches!(self, Type::F32 | Type::Vec8F | Type::Mask8)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::I64 => write!(f, "i64"),
            Type::U64 => write!(f, "u64"),
            Type::F32 => write!(f, "f32"),
            Type::PtrF32 => write!(f, "ptr<f32>"),
            Type::PtrI64 => write!(f, "ptr<i64>"),
            Type::Vec8F => write!(f, "vec8f"),
            Type::Mask8 => write!(f, "mask8"),
            Type::Void => write!(f, "void"),
        }
    }
}

/// Virtual register (SSA value or explicit mutable loop-carried accumulator slot).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct VReg(pub u32);

impl fmt::Display for VReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Basic block identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

/// Memory access region annotation for static disjointness verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegionAccess {
    ReadOnly,
    ReadWrite,
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: Type,
    pub vreg: VReg,
    pub access: Option<RegionAccess>,
    pub align: Option<u32>,
    /// Names of other parameters statically guaranteed not to alias this pointer.
    pub disjoint_from: Vec<String>,
}

/// Explicit register pressure budgets checked by the register allocator.
#[derive(Debug, Clone, Copy, Default)]
pub struct RegBudget {
    pub max_live_gpr: Option<usize>,
    pub max_live_vec: Option<usize>,
}

/// Comparison predicate for both scalar `i64`/`f32` and vector `vec8f`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Cache prefetch locality hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefetchLevel {
    L1,  // prefetcht0
    L2,  // prefetcht1
    Nta, // prefetchnta
}

/// A single low-level Silica instruction.
/// Every instruction maps deterministically to 1 (or a small fixed sequence) of x86-64 instructions.
#[derive(Debug, Clone)]
pub enum Inst {
    // --- Constants & Moves ---
    ConstI64 { dst: VReg, val: i64 },
    ConstF32 { dst: VReg, val: f32 },
    Mov { dst: VReg, src: VReg },

    // --- Scalar Integer Arithmetic (GPR) ---
    AddI64 { dst: VReg, a: VReg, b: VReg },
    SubI64 { dst: VReg, a: VReg, b: VReg },
    MulI64 { dst: VReg, a: VReg, b: VReg },
    ShlI64 { dst: VReg, a: VReg, imm: u8 },
    AddImmI64 { dst: VReg, a: VReg, imm: i32 },
    /// Guaranteed branchless scalar integer select (`cmp` + `cmovcc`)
    SelectI64 { dst: VReg, op: CmpOp, lhs: VReg, rhs: VReg, if_true: VReg, if_false: VReg },

    // --- Scalar Float Arithmetic (XMM) ---
    AddF32 { dst: VReg, a: VReg, b: VReg },
    SubF32 { dst: VReg, a: VReg, b: VReg },
    MulF32 { dst: VReg, a: VReg, b: VReg },
    FmaF32 { dst: VReg, a: VReg, b: VReg, c: VReg }, // a * b + c
    /// Guaranteed branchless scalar f32 select (`vcmpss` + `vblendvps`)
    SelectF32 { dst: VReg, op: CmpOp, lhs: VReg, rhs: VReg, if_true: VReg, if_false: VReg },

    // --- Scalar Memory ---
    LoadF32 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    StoreF32 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg },
    LoadI64 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    StoreI64 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg },

    // --- Cache Control ---
    Prefetch { level: PrefetchLevel, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },

    // --- AVX2 / FMA 256-bit Vector Ops (YMM) ---
    Splat8 { dst: VReg, scalar: VReg },
    Zero8 { dst: VReg },
    Load8 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32, aligned: bool },
    Store8 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg, aligned: bool },
    /// Non-temporal streaming store (`vmovntps`, requires 32B alignment)
    Store8Stream { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg },
    VAdd8 { dst: VReg, a: VReg, b: VReg },
    VSub8 { dst: VReg, a: VReg, b: VReg },
    VMul8 { dst: VReg, a: VReg, b: VReg },
    /// Fused multiply-add: dst = a * b + c (`vfmadd231ps`)
    VFma8 { dst: VReg, a: VReg, b: VReg, c: VReg },
    VMax8 { dst: VReg, a: VReg, b: VReg },
    VMin8 { dst: VReg, a: VReg, b: VReg },
    /// Lane-wise float comparison producing Mask8 (`vcmpps`)
    VCmp8 { dst: VReg, op: CmpOp, a: VReg, b: VReg },
    /// Guaranteed branchless masked blend: dst = mask ? if_true : if_false (`vblendvps`)
    VSelect8 { dst: VReg, mask: VReg, if_true: VReg, if_false: VReg },
    /// Horizontal sum of 8 f32 lanes -> scalar F32
    VReduceAdd8 { dst: VReg, src: VReg },
}

impl Inst {
    /// Returns the destination VReg written by this instruction, if any.
    pub fn dst(&self) -> Option<VReg> {
        match *self {
            Inst::ConstI64 { dst, .. }
            | Inst::ConstF32 { dst, .. }
            | Inst::Mov { dst, .. }
            | Inst::AddI64 { dst, .. }
            | Inst::SubI64 { dst, .. }
            | Inst::MulI64 { dst, .. }
            | Inst::ShlI64 { dst, .. }
            | Inst::AddImmI64 { dst, .. }
            | Inst::SelectI64 { dst, .. }
            | Inst::AddF32 { dst, .. }
            | Inst::SubF32 { dst, .. }
            | Inst::MulF32 { dst, .. }
            | Inst::FmaF32 { dst, .. }
            | Inst::SelectF32 { dst, .. }
            | Inst::LoadF32 { dst, .. }
            | Inst::LoadI64 { dst, .. }
            | Inst::Splat8 { dst, .. }
            | Inst::Zero8 { dst }
            | Inst::Load8 { dst, .. }
            | Inst::VAdd8 { dst, .. }
            | Inst::VSub8 { dst, .. }
            | Inst::VMul8 { dst, .. }
            | Inst::VFma8 { dst, .. }
            | Inst::VMax8 { dst, .. }
            | Inst::VMin8 { dst, .. }
            | Inst::VCmp8 { dst, .. }
            | Inst::VSelect8 { dst, .. }
            | Inst::VReduceAdd8 { dst, .. } => Some(dst),
            Inst::StoreF32 { .. }
            | Inst::StoreI64 { .. }
            | Inst::Prefetch { .. }
            | Inst::Store8 { .. }
            | Inst::Store8Stream { .. } => None,
        }
    }

    /// Calls `f` for every source VReg read by this instruction.
    pub fn for_each_use(&self, mut f: impl FnMut(VReg)) {
        match *self {
            Inst::ConstI64 { .. } | Inst::ConstF32 { .. } | Inst::Zero8 { .. } => {}
            Inst::Mov { src, .. }
            | Inst::Splat8 { scalar: src, .. }
            | Inst::VReduceAdd8 { src, .. } => f(src),
            Inst::ShlI64 { a, .. } | Inst::AddImmI64 { a, .. } => f(a),
            Inst::AddI64 { a, b, .. }
            | Inst::SubI64 { a, b, .. }
            | Inst::MulI64 { a, b, .. }
            | Inst::AddF32 { a, b, .. }
            | Inst::SubF32 { a, b, .. }
            | Inst::MulF32 { a, b, .. }
            | Inst::VAdd8 { a, b, .. }
            | Inst::VSub8 { a, b, .. }
            | Inst::VMul8 { a, b, .. }
            | Inst::VMax8 { a, b, .. }
            | Inst::VMin8 { a, b, .. }
            | Inst::VCmp8 { a, b, .. } => {
                f(a);
                f(b);
            }
            Inst::FmaF32 { a, b, c, .. } | Inst::VFma8 { a, b, c, .. } => {
                f(a);
                f(b);
                f(c);
            }
            Inst::VSelect8 { mask, if_true, if_false, .. } => {
                f(mask);
                f(if_true);
                f(if_false);
            }
            Inst::SelectI64 { lhs, rhs, if_true, if_false, .. }
            | Inst::SelectF32 { lhs, rhs, if_true, if_false, .. } => {
                f(lhs);
                f(rhs);
                f(if_true);
                f(if_false);
            }
            Inst::LoadF32 { base, index, .. }
            | Inst::LoadI64 { base, index, .. }
            | Inst::Load8 { base, index, .. }
            | Inst::Prefetch { base, index, .. } => {
                f(base);
                if let Some(idx) = index {
                    f(idx);
                }
            }
            Inst::StoreF32 { base, index, val, .. }
            | Inst::StoreI64 { base, index, val, .. }
            | Inst::Store8 { base, index, val, .. }
            | Inst::Store8Stream { base, index, val, .. } => {
                f(base);
                if let Some(idx) = index {
                    f(idx);
                }
                f(val);
            }
        }
    }
}

/// Block terminator — explicit speculation with branch probability metadata.
#[derive(Debug, Clone)]
pub enum Terminator {
    Jump(BlockId),
    /// Explicit predicted branch comparing two I64 values.
    BranchI64 {
        op: CmpOp,
        lhs: VReg,
        rhs: VReg,
        prob_taken: f32,
        taken: BlockId,
        not_taken: BlockId,
    },
    /// Explicit predicted branch comparing two F32 values.
    BranchF32 {
        op: CmpOp,
        lhs: VReg,
        rhs: VReg,
        prob_taken: f32,
        taken: BlockId,
        not_taken: BlockId,
    },
    Return(Option<VReg>),
}

impl Terminator {
    pub fn for_each_use(&self, mut f: impl FnMut(VReg)) {
        match *self {
            Terminator::Jump(_) => {}
            Terminator::BranchI64 { lhs, rhs, .. } | Terminator::BranchF32 { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            Terminator::Return(Some(v)) => f(v),
            Terminator::Return(None) => {}
        }
    }
}

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub id: BlockId,
    pub label: String,
    /// Optional byte alignment before this block (e.g., 32 for Zen 3 Op Cache / DSB).
    pub align: Option<u32>,
    /// True if this block is the hot body of a loop (used by static uarch analyzer).
    pub is_loop_body: bool,
    pub insts: Vec<Inst>,
    pub term: Terminator,
}

#[derive(Debug, Clone)]
pub struct Kernel {
    pub name: String,
    pub target: String,
    pub budget: RegBudget,
    pub params: Vec<Param>,
    pub ret_ty: Type,
    /// Type of every VReg indexed by `VReg.0`.
    pub vreg_types: Vec<Type>,
    pub blocks: Vec<BasicBlock>,
}

#[derive(Debug, Clone)]
pub struct Module {
    pub kernels: Vec<Kernel>,
}
