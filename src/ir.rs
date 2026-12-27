#![allow(dead_code)]
//! Core Intermediate Representation (IR) for Silica v0.2.
//!
//! Silica IR is a typed, structured, microarchitecture-explicit SSA IR designed
//! for deterministic 1:1 lowering to x86-64 (scalar + AVX2/FMA/F16C/BMI) without
//! hidden mid-end heuristics.

use std::fmt;

/// Primitive scalar and SIMD vector types in Silica v0.2 (x86-64 AVX2/FMA/F16C).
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
    /// 64-bit memory pointer to `i32` elements (GPR)
    PtrI32,
    /// 64-bit memory pointer to `u8` elements (GPR)
    PtrU8,
    /// 64-bit memory pointer to IEEE-754 `f16` (stored as `u16`) elements (GPR)
    PtrF16,
    /// 256-bit AVX2 vector of 8 x f32 (YMM)
    Vec8F,
    /// 256-bit AVX2 vector of 8 x i32 (YMM)
    Vec8I32,
    /// 256-bit AVX2 lane mask of 8 x 32-bit lane masks (YMM, high bit per lane)
    Mask8,
    /// Unit / void (for stores, prefetches, fences, control flow)
    Void,
}

impl Type {
    pub fn is_gpr(self) -> bool {
        matches!(
            self,
            Type::I64
                | Type::U64
                | Type::PtrF32
                | Type::PtrI64
                | Type::PtrI32
                | Type::PtrU8
                | Type::PtrF16
        )
    }

    pub fn is_vec(self) -> bool {
        matches!(self, Type::F32 | Type::Vec8F | Type::Vec8I32 | Type::Mask8)
    }

    pub fn is_ptr(self) -> bool {
        matches!(
            self,
            Type::PtrF32 | Type::PtrI64 | Type::PtrI32 | Type::PtrU8 | Type::PtrF16
        )
    }

    /// Element stride in bytes for pointer types.
    pub fn ptr_elem_scale(self) -> Option<u8> {
        match self {
            Type::PtrU8 => Some(1),
            Type::PtrF16 => Some(2),
            Type::PtrF32 | Type::PtrI32 => Some(4),
            Type::PtrI64 => Some(8),
            _ => None,
        }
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
            Type::PtrI32 => write!(f, "ptr<i32>"),
            Type::PtrU8 => write!(f, "ptr<u8>"),
            Type::PtrF16 => write!(f, "ptr<f16>"),
            Type::Vec8F => write!(f, "vec8f"),
            Type::Vec8I32 => write!(f, "vec8i32"),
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

    // --- Scalar Integer Arithmetic & Bitwise (GPR) ---
    AddI64 { dst: VReg, a: VReg, b: VReg },
    SubI64 { dst: VReg, a: VReg, b: VReg },
    MulI64 { dst: VReg, a: VReg, b: VReg },
    AndI64 { dst: VReg, a: VReg, b: VReg },
    OrI64 { dst: VReg, a: VReg, b: VReg },
    XorI64 { dst: VReg, a: VReg, b: VReg },
    ShlI64 { dst: VReg, a: VReg, imm: u8 },
    /// Logical right shift (`shr r64, imm8`)
    ShrI64 { dst: VReg, a: VReg, imm: u8 },
    /// Arithmetic right shift (`sar r64, imm8`)
    SarI64 { dst: VReg, a: VReg, imm: u8 },
    AddImmI64 { dst: VReg, a: VReg, imm: i32 },
    AndImmI64 { dst: VReg, a: VReg, imm: i32 },
    /// Population count (`popcnt r64, r64`)
    PopcntI64 { dst: VReg, a: VReg },
    /// Count trailing zeros (`tzcnt r64, r64`, BMI1)
    TzcntI64 { dst: VReg, a: VReg },
    /// Guaranteed branchless scalar integer select (`cmp` + `cmovcc`)
    SelectI64 { dst: VReg, op: CmpOp, lhs: VReg, rhs: VReg, if_true: VReg, if_false: VReg },

    // --- Scalar Float Arithmetic & Conversions (XMM) ---
    AddF32 { dst: VReg, a: VReg, b: VReg },
    SubF32 { dst: VReg, a: VReg, b: VReg },
    MulF32 { dst: VReg, a: VReg, b: VReg },
    FmaF32 { dst: VReg, a: VReg, b: VReg, c: VReg }, // a * b + c
    /// Convert signed 64-bit integer to scalar f32 (`vcvtsi2ss`)
    I64ToF32 { dst: VReg, a: VReg },
    /// Guaranteed branchless scalar f32 select (`vcmpss` + `vblendvps`)
    SelectF32 { dst: VReg, op: CmpOp, lhs: VReg, rhs: VReg, if_true: VReg, if_false: VReg },

    // --- Scalar Memory ---
    LoadF32 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    StoreF32 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg },
    LoadI64 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    StoreI64 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg },
    /// Sign-extending 32-bit integer load (`movsxd r64, dword [mem]`)
    LoadI32 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    /// 32-bit integer store (`mov dword [mem], r32`)
    StoreI32 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg },
    /// Zero-extending 8-bit load (`movzx r64, byte [mem]`)
    LoadU8 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    /// 8-bit store (`mov byte [mem], r8`)
    StoreU8 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg },
    /// Scalar IEEE-754 f16 load converted to f32 (`vcvtph2ps` on 16-bit mem)
    LoadF16 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },

    // --- Cache & Memory Ordering Control ---
    Prefetch { level: PrefetchLevel, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    /// Explicit store fence (`sfence`, required after non-temporal `Store8Stream`)
    Sfence,

    // --- AVX2 / FMA / F16C 256-bit Float Vector Ops (YMM, Vec8F) ---
    Splat8 { dst: VReg, scalar: VReg },
    Zero8 { dst: VReg },
    Load8 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32, aligned: bool },
    /// Load 8 IEEE-754 f16 values from memory and widen to `vec8f` (`vcvtph2ps ymm, [mem]`, F16C)
    Load8F16ToF32 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    Store8 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg, aligned: bool },
    /// Non-temporal streaming store (`vmovntps`, requires 32B alignment + `Sfence`)
    Store8Stream { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg },
    VAdd8 { dst: VReg, a: VReg, b: VReg },
    VSub8 { dst: VReg, a: VReg, b: VReg },
    VMul8 { dst: VReg, a: VReg, b: VReg },
    /// Fused multiply-add: dst = a * b + c (`vfmadd231ps`)
    VFma8 { dst: VReg, a: VReg, b: VReg, c: VReg },
    VMax8 { dst: VReg, a: VReg, b: VReg },
    VMin8 { dst: VReg, a: VReg, b: VReg },
    /// Square root of 8 f32 lanes (`vsqrtps`)
    VSqrt8 { dst: VReg, a: VReg },
    /// Fast reciprocal square root approximation of 8 f32 lanes (`vrsqrtps`)
    VRsqrt8 { dst: VReg, a: VReg },
    /// Cross-lane permute of `src` using `indices: Vec8I32` (`vpermps`)
    VPerm8 { dst: VReg, indices: VReg, src: VReg },
    /// Lane-wise float comparison producing Mask8 (`vcmpps`)
    VCmp8 { dst: VReg, op: CmpOp, a: VReg, b: VReg },
    /// Guaranteed branchless masked blend: dst = mask ? if_true : if_false (`vblendvps`)
    VSelect8 { dst: VReg, mask: VReg, if_true: VReg, if_false: VReg },
    /// Horizontal sum of 8 f32 lanes -> scalar F32
    VReduceAdd8 { dst: VReg, src: VReg },

    // --- AVX2 256-bit Integer Vector Ops (YMM, Vec8I32) ---
    Zero8I32 { dst: VReg },
    /// Broadcast low 32 bits of `scalar: I64` into 8 x i32 lanes (`vmovd` + `vpbroadcastd`)
    Splat8I32 { dst: VReg, scalar: VReg },
    Load8I32 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32, aligned: bool },
    /// Load 8 x u8 from memory and zero-extend directly into `vec8i32` (`vpmovzxbd ymm, qword [mem]`)
    Load8U8ToI32 { dst: VReg, base: VReg, index: Option<VReg>, scale: u8, disp: i32 },
    Store8I32 { base: VReg, index: Option<VReg>, scale: u8, disp: i32, val: VReg, aligned: bool },
    VAdd8I32 { dst: VReg, a: VReg, b: VReg },
    VSub8I32 { dst: VReg, a: VReg, b: VReg },
    VMul8I32 { dst: VReg, a: VReg, b: VReg },
    VMax8I32 { dst: VReg, a: VReg, b: VReg },
    VMin8I32 { dst: VReg, a: VReg, b: VReg },
    /// Convert 8 x i32 -> 8 x f32 (`vcvtdq2ps`)
    VCvtI32ToF32 { dst: VReg, src: VReg },
    /// Horizontal sum of 8 x i32 lanes -> sign-extended scalar I64
    VReduceAdd8I32 { dst: VReg, src: VReg },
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
            | Inst::AndI64 { dst, .. }
            | Inst::OrI64 { dst, .. }
            | Inst::XorI64 { dst, .. }
            | Inst::ShlI64 { dst, .. }
            | Inst::ShrI64 { dst, .. }
            | Inst::SarI64 { dst, .. }
            | Inst::AddImmI64 { dst, .. }
            | Inst::AndImmI64 { dst, .. }
            | Inst::PopcntI64 { dst, .. }
            | Inst::TzcntI64 { dst, .. }
            | Inst::SelectI64 { dst, .. }
            | Inst::AddF32 { dst, .. }
            | Inst::SubF32 { dst, .. }
            | Inst::MulF32 { dst, .. }
            | Inst::FmaF32 { dst, .. }
            | Inst::I64ToF32 { dst, .. }
            | Inst::SelectF32 { dst, .. }
            | Inst::LoadF32 { dst, .. }
            | Inst::LoadI64 { dst, .. }
            | Inst::LoadI32 { dst, .. }
            | Inst::LoadU8 { dst, .. }
            | Inst::LoadF16 { dst, .. }
            | Inst::Splat8 { dst, .. }
            | Inst::Zero8 { dst }
            | Inst::Load8 { dst, .. }
            | Inst::Load8F16ToF32 { dst, .. }
            | Inst::VAdd8 { dst, .. }
            | Inst::VSub8 { dst, .. }
            | Inst::VMul8 { dst, .. }
            | Inst::VFma8 { dst, .. }
            | Inst::VMax8 { dst, .. }
            | Inst::VMin8 { dst, .. }
            | Inst::VSqrt8 { dst, .. }
            | Inst::VRsqrt8 { dst, .. }
            | Inst::VPerm8 { dst, .. }
            | Inst::VCmp8 { dst, .. }
            | Inst::VSelect8 { dst, .. }
            | Inst::VReduceAdd8 { dst, .. }
            | Inst::Zero8I32 { dst }
            | Inst::Splat8I32 { dst, .. }
            | Inst::Load8I32 { dst, .. }
            | Inst::Load8U8ToI32 { dst, .. }
            | Inst::VAdd8I32 { dst, .. }
            | Inst::VSub8I32 { dst, .. }
            | Inst::VMul8I32 { dst, .. }
            | Inst::VMax8I32 { dst, .. }
            | Inst::VMin8I32 { dst, .. }
            | Inst::VCvtI32ToF32 { dst, .. }
            | Inst::VReduceAdd8I32 { dst, .. } => Some(dst),
            Inst::StoreF32 { .. }
            | Inst::StoreI64 { .. }
            | Inst::StoreI32 { .. }
            | Inst::StoreU8 { .. }
            | Inst::Prefetch { .. }
            | Inst::Sfence
            | Inst::Store8 { .. }
            | Inst::Store8Stream { .. }
            | Inst::Store8I32 { .. } => None,
        }
    }

    /// Calls `f` for every source VReg read by this instruction.
    pub fn for_each_use(&self, mut f: impl FnMut(VReg)) {
        match *self {
            Inst::ConstI64 { .. }
            | Inst::ConstF32 { .. }
            | Inst::Zero8 { .. }
            | Inst::Zero8I32 { .. }
            | Inst::Sfence => {}
            Inst::Mov { src, .. }
            | Inst::Splat8 { scalar: src, .. }
            | Inst::Splat8I32 { scalar: src, .. }
            | Inst::VReduceAdd8 { src, .. }
            | Inst::VReduceAdd8I32 { src, .. }
            | Inst::VCvtI32ToF32 { src, .. } => f(src),
            Inst::ShlI64 { a, .. }
            | Inst::ShrI64 { a, .. }
            | Inst::SarI64 { a, .. }
            | Inst::AddImmI64 { a, .. }
            | Inst::AndImmI64 { a, .. }
            | Inst::PopcntI64 { a, .. }
            | Inst::TzcntI64 { a, .. }
            | Inst::I64ToF32 { a, .. }
            | Inst::VSqrt8 { a, .. }
            | Inst::VRsqrt8 { a, .. } => f(a),
            Inst::AddI64 { a, b, .. }
            | Inst::SubI64 { a, b, .. }
            | Inst::MulI64 { a, b, .. }
            | Inst::AndI64 { a, b, .. }
            | Inst::OrI64 { a, b, .. }
            | Inst::XorI64 { a, b, .. }
            | Inst::AddF32 { a, b, .. }
            | Inst::SubF32 { a, b, .. }
            | Inst::MulF32 { a, b, .. }
            | Inst::VAdd8 { a, b, .. }
            | Inst::VSub8 { a, b, .. }
            | Inst::VMul8 { a, b, .. }
            | Inst::VMax8 { a, b, .. }
            | Inst::VMin8 { a, b, .. }
            | Inst::VCmp8 { a, b, .. }
            | Inst::VAdd8I32 { a, b, .. }
            | Inst::VSub8I32 { a, b, .. }
            | Inst::VMul8I32 { a, b, .. }
            | Inst::VMax8I32 { a, b, .. }
            | Inst::VMin8I32 { a, b, .. } => {
                f(a);
                f(b);
            }
            Inst::VPerm8 { indices, src, .. } => {
                f(indices);
                f(src);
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
            | Inst::LoadI32 { base, index, .. }
            | Inst::LoadU8 { base, index, .. }
            | Inst::LoadF16 { base, index, .. }
            | Inst::Load8 { base, index, .. }
            | Inst::Load8F16ToF32 { base, index, .. }
            | Inst::Load8I32 { base, index, .. }
            | Inst::Load8U8ToI32 { base, index, .. }
            | Inst::Prefetch { base, index, .. } => {
                f(base);
                if let Some(idx) = index {
                    f(idx);
                }
            }
            Inst::StoreF32 { base, index, val, .. }
            | Inst::StoreI64 { base, index, val, .. }
            | Inst::StoreI32 { base, index, val, .. }
            | Inst::StoreU8 { base, index, val, .. }
            | Inst::Store8 { base, index, val, .. }
            | Inst::Store8Stream { base, index, val, .. }
            | Inst::Store8I32 { base, index, val, .. } => {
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

/// Concrete CPU microarchitecture profile used for `target.*` compile-time queries.
#[derive(Debug, Clone, Copy)]
pub struct TargetProfile {
    pub name: &'static str,
    pub vec_bits: usize,
    pub cache_line_bytes: usize,
    pub dsb_align: usize,
    pub alloc_vec_regs: usize,
    pub fma_latency: usize,
    pub fma_pipes: usize,
    pub load_pipes: usize,
}

impl TargetProfile {
    pub fn from_name(name: &str) -> Self {
        match name {
            "zen4" | "zen5" => Self {
                name: if name == "zen5" { "zen5" } else { "zen4" },
                vec_bits: 256, // AVX2 backend today; 32B vector loads
                cache_line_bytes: 64,
                dsb_align: 64,
                alloc_vec_regs: 14,
                fma_latency: 4,
                fma_pipes: 2,
                load_pipes: 2,
            },
            "skylake" | "golden_cove" | "raptor_lake" => Self {
                name: "skylake",
                vec_bits: 256,
                cache_line_bytes: 64,
                dsb_align: 32,
                alloc_vec_regs: 14,
                fma_latency: 4,
                fma_pipes: 2,
                load_pipes: 2,
            },
            _ => Self {
                name: "zen3",
                vec_bits: 256,
                cache_line_bytes: 64,
                dsb_align: 32,
                alloc_vec_regs: 14,
                fma_latency: 4,
                fma_pipes: 2,
                load_pipes: 2,
            },
        }
    }

    /// Number of SIMD lanes for an element of `elem_bytes` in the current vector width.
    pub fn vec_lanes(&self, elem_bytes: usize) -> usize {
        // Silica v0.2 AVX2 ops operate on 8-lane vectors (vec8f / vec8i32 / load8_f16 / load8_u8).
        let _ = elem_bytes;
        self.vec_bits / 32
    }

    /// Computes a deterministic, zero-spill unroll factor `U` and human/LLM-readable reason
    /// from ILP (latency * pipes), allocatable vector registers, and 64B cache-line geometry.
    pub fn auto_unroll(
        &self,
        elem_bytes: usize,
        chains: usize,
        invariants: usize,
        temps_per_lane: usize,
    ) -> (usize, String) {
        let chains = chains.max(1);
        let u_ilp = (self.fma_latency * self.fma_pipes).max(1);
        let avail_regs = self.alloc_vec_regs.saturating_sub(invariants + temps_per_lane);
        let u_reg = (avail_regs / chains).max(1);

        let lanes = self.vec_lanes(elem_bytes);
        let load_bytes = (elem_bytes * lanes).max(1);
        let line_mult = (self.cache_line_bytes / load_bytes).max(1);

        let cap = u_ilp.min(u_reg).min(8);
        // Prefer the largest power-of-2 <= cap that is a multiple of line_mult when possible.
        let mut chosen = 1usize;
        for cand in [8usize, 4, 2, 1] {
            if cand <= cap && (cand >= line_mult && cand % line_mult == 0) {
                chosen = cand;
                break;
            }
        }
        if chosen == 1 && cap >= 2 && cap < line_mult {
            chosen = if cap >= 4 { 4 } else { 2 };
        }

        let bound_by = if u_reg <= u_ilp {
            format!(
                "reg_budget={} (avail={}, chains={}) & {}B cache_line (mult={})",
                self.alloc_vec_regs, avail_regs, chains, self.cache_line_bytes, line_mult
            )
        } else {
            format!(
                "ilp={} ({}cyc*{}pipes) & {}B cache_line (mult={})",
                u_ilp, self.fma_latency, self.fma_pipes, self.cache_line_bytes, line_mult
            )
        };
        (chosen, bound_by)
    }
}

/// Recorded decision from a `target.auto_unroll(...)` query for JSON diagnostics.
#[derive(Debug, Clone)]
pub struct ResolvedUnroll {
    pub name: String,
    pub factor: usize,
    pub reason: String,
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
    /// Compile-time `target.auto_unroll(...)` decisions resolved for this kernel.
    pub resolved_unrolls: Vec<ResolvedUnroll>,
}

#[derive(Debug, Clone)]
pub struct Module {
    pub kernels: Vec<Kernel>,
    /// Optional in-file reference `spec` functions (matched by name to `kernels`).
    pub specs: Vec<Kernel>,
}
