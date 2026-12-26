#![allow(dead_code)]
//! Reference IR interpreter, `objdump` disassembly oracle, and in-file `spec`
//! differential verifier for Silica v0.2.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::codegen::{CompiledKernel, JitKernel};
use crate::ir::{BlockId, CmpOp, Inst, Kernel, RegionAccess, Terminator, Type, VReg};

const MAX_STEPS: usize = 20_000_000;
const EDGE_LENGTHS: &[usize] = &[0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 129];

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Runtime value held in a Silica virtual register during interpretation.
#[derive(Debug, Clone, Copy)]
pub enum Value {
    I64(i64),
    F32(f32),
    Vec8F([f32; 8]),
    Vec8I32([i32; 8]),
    Mask8([u32; 8]),
    Void,
}

/// 64-byte-aligned heap buffer for safe AVX2/AVX-512 aligned loads and stores.
pub(crate) struct AlignedBuf<T: Copy> {
    ptr: *mut T,
    len: usize,
    layout: Layout,
}

impl<T: Copy> AlignedBuf<T> {
    pub(crate) fn new_zeroed(len: usize) -> Self {
        let cap = len.max(1);
        let bytes = cap
            .checked_mul(std::mem::size_of::<T>())
            .expect("AlignedBuf size overflow");
        let align = 64usize.max(std::mem::align_of::<T>());
        let padded_bytes = (bytes + align - 1) & !(align - 1);
        let layout = Layout::from_size_align(padded_bytes.max(align), align)
            .expect("invalid AlignedBuf layout");
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Self {
            ptr: raw as *mut T,
            len,
            layout,
        }
    }

    pub(crate) fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    pub(crate) fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub(crate) fn clone_buf(&self) -> Self {
        let mut copy = Self::new_zeroed(self.len);
        if self.len > 0 {
            copy.as_mut_slice().copy_from_slice(self.as_slice());
        }
        copy
    }
}

impl<T: Copy> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr as *mut u8, self.layout);
        }
    }
}

// =============================================================================
// IEEE-754 Binary16 (f16) <-> Binary32 (f32) Exact Conversions
// =============================================================================

/// Exact IEEE-754 binary16 -> binary32 conversion handling signed zero,
/// subnormals, normals, infinity, and NaN.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal binary16: value = mant * 2^-24.
            // Shift left until the implicit leading 1 reaches bit 10 (0x0400).
            let mut m = mant;
            let mut e: u32 = 113; // 127 - 14
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7f80_0000
        } else {
            // Preserve NaN payload and set quiet NaN bit.
            sign | 0x7fc0_0000 | (mant << 13)
        }
    } else {
        let f32_exp = exp + 112; // exp - 15 + 127
        sign | (f32_exp << 23) | (mant << 13)
    };

    f32::from_bits(f32_bits)
}

/// Exact IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even)
/// handling signed zero, subnormals, normals, overflow to inf, and NaN.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        // Quiet NaN with preserved payload.
        return sign | 0x7e00 | ((mant >> 13) as u16);
    }

    if exp == 0 {
        // f32 zero or subnormal underflows to signed f16 zero.
        return sign;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow to signed infinity.
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        // Underflow to signed zero.
        return sign;
    }

    if unbiased < -14 {
        // Subnormal binary16 range: unbiased in -25..=-15.
        let sig = mant | 0x0080_0000;
        let shift = (-1 - unbiased) as u32; // 14..=24
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        let mut res = sig >> shift;
        if rem > half || (rem == half && (res & 1) != 0) {
            res += 1;
        }
        return sign | (res as u16);
    }

    // Normal binary16 range: unbiased in -14..=15.
    let mut h_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1fff;
    let mut h_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
        }
    }

    if h_exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((h_exp as u16) << 10) | (h_mant as u16)
    }
}

// =============================================================================
// Reference Silica IR Interpreter
// =============================================================================

/// Interpret a Silica IR [`Kernel`] on concrete [`Value`] arguments.
///
/// Pointer parameters are passed as `Value::I64(ptr as usize as i64)`.
pub fn eval_kernel(kernel: &Kernel, args: &[Value]) -> Result<Value, String> {
    if args.len() != kernel.params.len() {
        return Err(format!(
            "kernel '{}': expected {} args, got {}",
            kernel.name,
            kernel.params.len(),
            args.len()
        ));
    }
    if kernel.blocks.is_empty() {
        return Err(format!("kernel '{}' has no basic blocks", kernel.name));
    }

    let mut regs: Vec<Option<Value>> = vec![None; kernel.vreg_types.len()];
    for (param, &val) in kernel.params.iter().zip(args.iter()) {
        set_reg(&mut regs, param.vreg, val)?;
    }

    let mut block_map: HashMap<BlockId, usize> = HashMap::with_capacity(kernel.blocks.len());
    for (idx, bb) in kernel.blocks.iter().enumerate() {
        block_map.insert(bb.id, idx);
    }

    let mut cur_block = 0usize;
    let mut steps = 0usize;

    loop {
        let bb = &kernel.blocks[cur_block];
        for inst in &bb.insts {
            steps += 1;
            if steps > MAX_STEPS {
                return Err("step limit exceeded".into());
            }
            exec_inst(inst, &mut regs)?;
        }

        steps += 1;
        if steps > MAX_STEPS {
            return Err("step limit exceeded".into());
        }

        match bb.term {
            Terminator::Jump(target) => {
                cur_block = *block_map
                    .get(&target)
                    .ok_or_else(|| format!("unknown target block {:?}", target))?;
            }
            Terminator::BranchI64 {
                op,
                lhs,
                rhs,
                taken,
                not_taken,
                ..
            } => {
                let l = get_i64(&regs, lhs)?;
                let r = get_i64(&regs, rhs)?;
                let target = if cmp_i64(op, l, r) { taken } else { not_taken };
                cur_block = *block_map
                    .get(&target)
                    .ok_or_else(|| format!("unknown target block {:?}", target))?;
            }
            Terminator::BranchF32 {
                op,
                lhs,
                rhs,
                taken,
                not_taken,
                ..
            } => {
                let l = get_f32(&regs, lhs)?;
                let r = get_f32(&regs, rhs)?;
                let target = if cmp_f32(op, l, r) { taken } else { not_taken };
                cur_block = *block_map
                    .get(&target)
                    .ok_or_else(|| format!("unknown target block {:?}", target))?;
            }
            Terminator::Return(Some(v)) => {
                return get_val(&regs, v);
            }
            Terminator::Return(None) => {
                return Ok(Value::Void);
            }
        }
    }
}

fn exec_inst(inst: &Inst, regs: &mut [Option<Value>]) -> Result<(), String> {
    match *inst {
        Inst::ConstI64 { dst, val } => set_reg(regs, dst, Value::I64(val))?,
        Inst::ConstF32 { dst, val } => set_reg(regs, dst, Value::F32(val))?,
        Inst::Mov { dst, src } => {
            let v = get_val(regs, src)?;
            set_reg(regs, dst, v)?;
        }

        // --- Scalar Integer Arithmetic & Bitwise ---
        Inst::AddI64 { dst, a, b } => {
            let v = get_i64(regs, a)?.wrapping_add(get_i64(regs, b)?);
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::SubI64 { dst, a, b } => {
            let v = get_i64(regs, a)?.wrapping_sub(get_i64(regs, b)?);
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::MulI64 { dst, a, b } => {
            let v = get_i64(regs, a)?.wrapping_mul(get_i64(regs, b)?);
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::AndI64 { dst, a, b } => {
            let v = get_i64(regs, a)? & get_i64(regs, b)?;
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::OrI64 { dst, a, b } => {
            let v = get_i64(regs, a)? | get_i64(regs, b)?;
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::XorI64 { dst, a, b } => {
            let v = get_i64(regs, a)? ^ get_i64(regs, b)?;
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::ShlI64 { dst, a, imm } => {
            let v = get_i64(regs, a)?.wrapping_shl((imm & 63) as u32);
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::ShrI64 { dst, a, imm } => {
            let v = (get_i64(regs, a)? as u64).wrapping_shr((imm & 63) as u32) as i64;
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::SarI64 { dst, a, imm } => {
            let v = get_i64(regs, a)?.wrapping_shr((imm & 63) as u32);
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::AddImmI64 { dst, a, imm } => {
            let v = get_i64(regs, a)?.wrapping_add(imm as i64);
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::AndImmI64 { dst, a, imm } => {
            let v = get_i64(regs, a)? & (imm as i64);
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::PopcntI64 { dst, a } => {
            let v = (get_i64(regs, a)? as u64).count_ones() as i64;
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::TzcntI64 { dst, a } => {
            let v = (get_i64(regs, a)? as u64).trailing_zeros() as i64;
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::SelectI64 {
            dst,
            op,
            lhs,
            rhs,
            if_true,
            if_false,
        } => {
            let cond = cmp_i64(op, get_i64(regs, lhs)?, get_i64(regs, rhs)?);
            let v = if cond {
                get_i64(regs, if_true)?
            } else {
                get_i64(regs, if_false)?
            };
            set_reg(regs, dst, Value::I64(v))?;
        }

        // --- Scalar Float Arithmetic & Conversions ---
        Inst::AddF32 { dst, a, b } => {
            let v = get_f32(regs, a)? + get_f32(regs, b)?;
            set_reg(regs, dst, Value::F32(v))?;
        }
        Inst::SubF32 { dst, a, b } => {
            let v = get_f32(regs, a)? - get_f32(regs, b)?;
            set_reg(regs, dst, Value::F32(v))?;
        }
        Inst::MulF32 { dst, a, b } => {
            let v = get_f32(regs, a)? * get_f32(regs, b)?;
            set_reg(regs, dst, Value::F32(v))?;
        }
        Inst::FmaF32 { dst, a, b, c } => {
            let v = get_f32(regs, a)?.mul_add(get_f32(regs, b)?, get_f32(regs, c)?);
            set_reg(regs, dst, Value::F32(v))?;
        }
        Inst::I64ToF32 { dst, a } => {
            let v = get_i64(regs, a)? as f32;
            set_reg(regs, dst, Value::F32(v))?;
        }
        Inst::SelectF32 {
            dst,
            op,
            lhs,
            rhs,
            if_true,
            if_false,
        } => {
            let cond = cmp_f32(op, get_f32(regs, lhs)?, get_f32(regs, rhs)?);
            let v = if cond {
                get_f32(regs, if_true)?
            } else {
                get_f32(regs, if_false)?
            };
            set_reg(regs, dst, Value::F32(v))?;
        }

        // --- Scalar Memory ---
        Inst::LoadF32 {
            dst,
            base,
            index,
            scale,
            disp,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = unsafe { std::ptr::read_unaligned(addr as *const f32) };
            set_reg(regs, dst, Value::F32(v))?;
        }
        Inst::StoreF32 {
            base,
            index,
            scale,
            disp,
            val,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = get_f32(regs, val)?;
            unsafe { std::ptr::write_unaligned(addr as *mut f32, v) };
        }
        Inst::LoadI64 {
            dst,
            base,
            index,
            scale,
            disp,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = unsafe { std::ptr::read_unaligned(addr as *const i64) };
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::StoreI64 {
            base,
            index,
            scale,
            disp,
            val,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = get_i64(regs, val)?;
            unsafe { std::ptr::write_unaligned(addr as *mut i64, v) };
        }
        Inst::LoadI32 {
            dst,
            base,
            index,
            scale,
            disp,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = unsafe { std::ptr::read_unaligned(addr as *const i32) } as i64;
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::StoreI32 {
            base,
            index,
            scale,
            disp,
            val,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = get_i64(regs, val)? as i32;
            unsafe { std::ptr::write_unaligned(addr as *mut i32, v) };
        }
        Inst::LoadU8 {
            dst,
            base,
            index,
            scale,
            disp,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = unsafe { std::ptr::read_unaligned(addr as *const u8) } as i64;
            set_reg(regs, dst, Value::I64(v))?;
        }
        Inst::StoreU8 {
            base,
            index,
            scale,
            disp,
            val,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = get_i64(regs, val)? as u8;
            unsafe { std::ptr::write_unaligned(addr as *mut u8, v) };
        }
        Inst::LoadF16 {
            dst,
            base,
            index,
            scale,
            disp,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let bits = unsafe { std::ptr::read_unaligned(addr as *const u16) };
            set_reg(regs, dst, Value::F32(f16_to_f32(bits)))?;
        }

        // --- Cache & Memory Ordering ---
        Inst::Prefetch { .. } | Inst::Sfence => {}

        // --- AVX2 / FMA / F16C 256-bit Float Vector Ops ---
        Inst::Splat8 { dst, scalar } => {
            let s = get_f32(regs, scalar)?;
            set_reg(regs, dst, Value::Vec8F([s; 8]))?;
        }
        Inst::Zero8 { dst } => {
            set_reg(regs, dst, Value::Vec8F([0.0; 8]))?;
        }
        Inst::Load8 {
            dst,
            base,
            index,
            scale,
            disp,
            ..
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = unsafe { std::ptr::read_unaligned(addr as *const [f32; 8]) };
            set_reg(regs, dst, Value::Vec8F(v))?;
        }
        Inst::Load8F16ToF32 {
            dst,
            base,
            index,
            scale,
            disp,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let raw = unsafe { std::ptr::read_unaligned(addr as *const [u16; 8]) };
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = f16_to_f32(raw[i]);
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::Store8 {
            base,
            index,
            scale,
            disp,
            val,
            ..
        }
        | Inst::Store8Stream {
            base,
            index,
            scale,
            disp,
            val,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = get_vec8f(regs, val)?;
            unsafe { std::ptr::write_unaligned(addr as *mut [f32; 8], v) };
        }
        Inst::VAdd8 { dst, a, b } => {
            let va = get_vec8f(regs, a)?;
            let vb = get_vec8f(regs, b)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = va[i] + vb[i];
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VSub8 { dst, a, b } => {
            let va = get_vec8f(regs, a)?;
            let vb = get_vec8f(regs, b)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = va[i] - vb[i];
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VMul8 { dst, a, b } => {
            let va = get_vec8f(regs, a)?;
            let vb = get_vec8f(regs, b)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = va[i] * vb[i];
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VFma8 { dst, a, b, c } => {
            let va = get_vec8f(regs, a)?;
            let vb = get_vec8f(regs, b)?;
            let vc = get_vec8f(regs, c)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = va[i].mul_add(vb[i], vc[i]);
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VMax8 { dst, a, b } => {
            let va = get_vec8f(regs, a)?;
            let vb = get_vec8f(regs, b)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                // Match x86 `vmaxps` semantics: `a > b ? a : b`.
                out[i] = if va[i] > vb[i] { va[i] } else { vb[i] };
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VMin8 { dst, a, b } => {
            let va = get_vec8f(regs, a)?;
            let vb = get_vec8f(regs, b)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                // Match x86 `vminps` semantics: `a < b ? a : b`.
                out[i] = if va[i] < vb[i] { va[i] } else { vb[i] };
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VSqrt8 { dst, a } => {
            let va = get_vec8f(regs, a)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = va[i].sqrt();
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VRsqrt8 { dst, a } => {
            let va = get_vec8f(regs, a)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = 1.0f32 / va[i].sqrt();
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VPerm8 { dst, indices, src } => {
            let idx = get_vec8i32(regs, indices)?;
            let vs = get_vec8f(regs, src)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = vs[(idx[i] as usize) & 7];
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VCmp8 { dst, op, a, b } => {
            let va = get_vec8f(regs, a)?;
            let vb = get_vec8f(regs, b)?;
            let mut mask = [0u32; 8];
            for i in 0..8 {
                if cmp_f32(op, va[i], vb[i]) {
                    mask[i] = 0xFFFF_FFFF;
                }
            }
            set_reg(regs, dst, Value::Mask8(mask))?;
        }
        Inst::VSelect8 {
            dst,
            mask,
            if_true,
            if_false,
        } => {
            let m = get_mask8(regs, mask)?;
            let vt = get_vec8f(regs, if_true)?;
            let vf = get_vec8f(regs, if_false)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = if (m[i] & 0x8000_0000) != 0 {
                    vt[i]
                } else {
                    vf[i]
                };
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VReduceAdd8 { dst, src } => {
            let s = get_vec8f(regs, src)?;
            // Match `vextractf128` + `vaddps` + `vhaddps` + `vhaddps` order.
            let p0 = s[0] + s[4];
            let p1 = s[1] + s[5];
            let p2 = s[2] + s[6];
            let p3 = s[3] + s[7];
            let sum = (p0 + p1) + (p2 + p3);
            set_reg(regs, dst, Value::F32(sum))?;
        }

        // --- AVX2 256-bit Integer Vector Ops ---
        Inst::Zero8I32 { dst } => {
            set_reg(regs, dst, Value::Vec8I32([0; 8]))?;
        }
        Inst::Splat8I32 { dst, scalar } => {
            let v = get_i64(regs, scalar)? as i32;
            set_reg(regs, dst, Value::Vec8I32([v; 8]))?;
        }
        Inst::Load8I32 {
            dst,
            base,
            index,
            scale,
            disp,
            ..
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = unsafe { std::ptr::read_unaligned(addr as *const [i32; 8]) };
            set_reg(regs, dst, Value::Vec8I32(v))?;
        }
        Inst::Load8U8ToI32 {
            dst,
            base,
            index,
            scale,
            disp,
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let raw = unsafe { std::ptr::read_unaligned(addr as *const [u8; 8]) };
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = raw[i] as i32;
            }
            set_reg(regs, dst, Value::Vec8I32(out))?;
        }
        Inst::Store8I32 {
            base,
            index,
            scale,
            disp,
            val,
            ..
        } => {
            let addr = calc_addr(regs, base, index, scale, disp)?;
            let v = get_vec8i32(regs, val)?;
            unsafe { std::ptr::write_unaligned(addr as *mut [i32; 8], v) };
        }
        Inst::VAdd8I32 { dst, a, b } => {
            let va = get_vec8i32(regs, a)?;
            let vb = get_vec8i32(regs, b)?;
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = va[i].wrapping_add(vb[i]);
            }
            set_reg(regs, dst, Value::Vec8I32(out))?;
        }
        Inst::VSub8I32 { dst, a, b } => {
            let va = get_vec8i32(regs, a)?;
            let vb = get_vec8i32(regs, b)?;
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = va[i].wrapping_sub(vb[i]);
            }
            set_reg(regs, dst, Value::Vec8I32(out))?;
        }
        Inst::VMul8I32 { dst, a, b } => {
            let va = get_vec8i32(regs, a)?;
            let vb = get_vec8i32(regs, b)?;
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = va[i].wrapping_mul(vb[i]);
            }
            set_reg(regs, dst, Value::Vec8I32(out))?;
        }
        Inst::VMax8I32 { dst, a, b } => {
            let va = get_vec8i32(regs, a)?;
            let vb = get_vec8i32(regs, b)?;
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = va[i].max(vb[i]);
            }
            set_reg(regs, dst, Value::Vec8I32(out))?;
        }
        Inst::VMin8I32 { dst, a, b } => {
            let va = get_vec8i32(regs, a)?;
            let vb = get_vec8i32(regs, b)?;
            let mut out = [0i32; 8];
            for i in 0..8 {
                out[i] = va[i].min(vb[i]);
            }
            set_reg(regs, dst, Value::Vec8I32(out))?;
        }
        Inst::VCvtI32ToF32 { dst, src } => {
            let vs = get_vec8i32(regs, src)?;
            let mut out = [0.0f32; 8];
            for i in 0..8 {
                out[i] = vs[i] as f32;
            }
            set_reg(regs, dst, Value::Vec8F(out))?;
        }
        Inst::VReduceAdd8I32 { dst, src } => {
            let vs = get_vec8i32(regs, src)?;
            let mut sum = 0i32;
            for x in vs {
                sum = sum.wrapping_add(x);
            }
            set_reg(regs, dst, Value::I64(sum as i64))?;
        }
    }
    Ok(())
}

fn set_reg(regs: &mut [Option<Value>], v: VReg, val: Value) -> Result<(), String> {
    let slot = regs
        .get_mut(v.0 as usize)
        .ok_or_else(|| format!("vreg {} out of bounds", v))?;
    *slot = Some(val);
    Ok(())
}

fn get_val(regs: &[Option<Value>], v: VReg) -> Result<Value, String> {
    regs.get(v.0 as usize)
        .and_then(|o| *o)
        .ok_or_else(|| format!("read of uninitialized or out-of-bounds vreg {}", v))
}

fn get_i64(regs: &[Option<Value>], v: VReg) -> Result<i64, String> {
    match get_val(regs, v)? {
        Value::I64(x) => Ok(x),
        other => Err(format!("expected I64 in {}, got {:?}", v, other)),
    }
}

fn get_f32(regs: &[Option<Value>], v: VReg) -> Result<f32, String> {
    match get_val(regs, v)? {
        Value::F32(x) => Ok(x),
        other => Err(format!("expected F32 in {}, got {:?}", v, other)),
    }
}

fn get_vec8f(regs: &[Option<Value>], v: VReg) -> Result<[f32; 8], String> {
    match get_val(regs, v)? {
        Value::Vec8F(x) => Ok(x),
        other => Err(format!("expected Vec8F in {}, got {:?}", v, other)),
    }
}

fn get_vec8i32(regs: &[Option<Value>], v: VReg) -> Result<[i32; 8], String> {
    match get_val(regs, v)? {
        Value::Vec8I32(x) => Ok(x),
        other => Err(format!("expected Vec8I32 in {}, got {:?}", v, other)),
    }
}

fn get_mask8(regs: &[Option<Value>], v: VReg) -> Result<[u32; 8], String> {
    match get_val(regs, v)? {
        Value::Mask8(x) => Ok(x),
        other => Err(format!("expected Mask8 in {}, got {:?}", v, other)),
    }
}

fn calc_addr(
    regs: &[Option<Value>],
    base: VReg,
    index: Option<VReg>,
    scale: u8,
    disp: i32,
) -> Result<usize, String> {
    let base_addr = get_i64(regs, base)? as usize;
    let idx_off = match index {
        Some(idx) => (get_i64(regs, idx)? as isize).wrapping_mul(scale as isize) as usize,
        None => 0,
    };
    Ok(base_addr
        .wrapping_add(idx_off)
        .wrapping_add(disp as isize as usize))
}

#[inline]
fn cmp_i64(op: CmpOp, l: i64, r: i64) -> bool {
    match op {
        CmpOp::Eq => l == r,
        CmpOp::Ne => l != r,
        CmpOp::Lt => l < r,
        CmpOp::Le => l <= r,
        CmpOp::Gt => l > r,
        CmpOp::Ge => l >= r,
    }
}

#[inline]
fn cmp_f32(op: CmpOp, l: f32, r: f32) -> bool {
    match op {
        CmpOp::Eq => l == r,
        CmpOp::Ne => l != r,
        CmpOp::Lt => l < r,
        CmpOp::Le => l <= r,
        CmpOp::Gt => l > r,
        CmpOp::Ge => l >= r,
    }
}

// =============================================================================
// Disassembly Oracle (`objdump`)
// =============================================================================

/// Verify that `machine_code` disassembles cleanly under `objdump -D -b binary -m i386:x86-64`
/// with zero `(bad)` instructions, returning the decoded instruction count.
pub fn verify_disassembly(machine_code: &[u8]) -> Result<usize, String> {
    if machine_code.is_empty() {
        return Err("cannot disassemble empty machine code".into());
    }

    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = std::env::temp_dir().join(format!(
        "silica_disasm_{}_{}.bin",
        std::process::id(),
        id
    ));
    std::fs::write(&tmp_path, machine_code)
        .map_err(|e| format!("failed to write temp disassembly file: {}", e))?;

    let output = Command::new("objdump")
        .args(["-D", "-b", "binary", "-m", "i386:x86-64"])
        .arg(&tmp_path)
        .output();

    let _ = std::fs::remove_file(&tmp_path);

    let output = output.map_err(|e| format!("failed to invoke objdump: {}", e))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("objdump failed: {}", stderr.trim()));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut insn_count = 0usize;

    for line in stdout.lines() {
        if line.contains("(bad)") {
            return Err(format!("objdump reported invalid instruction: {}", line.trim()));
        }
        // Instruction lines have the form: "   0:\t53                   \tpush   %rbx"
        let trimmed = line.trim_start();
        if let Some((addr_part, rest)) = trimmed.split_once(":\t") {
            if !addr_part.is_empty() && addr_part.bytes().all(|b| b.is_ascii_hexdigit()) {
                // Only count lines that carry a mnemonic (skip raw byte continuation lines).
                if let Some((_hex_bytes, mnemonic)) = rest.split_once('\t') {
                    if !mnemonic.trim().is_empty() {
                        insn_count += 1;
                    }
                }
            }
        }
    }

    if insn_count == 0 {
        return Err("objdump decoded 0 instructions".into());
    }
    Ok(insn_count)
}

// =============================================================================
// In-File `spec` Differential Verifier
// =============================================================================

#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub kernel_name: String,
    pub tested_lengths: Vec<usize>,
    pub all_passed: bool,
    pub max_rel_err: f64,
    pub decoded_insns: usize,
    pub error: Option<String>,
}

/// Deterministic fast PRNG (SplitMix64) for reproducible differential inputs.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    fn next_i32_range(&mut self, lo: i32, hi: i32) -> i32 {
        let span = (hi - lo + 1) as u64;
        lo + (self.next_u64() % span) as i32
    }

    fn next_u8(&mut self) -> u8 {
        (self.next_u64() & 0xff) as u8
    }
}

fn check_f32_close(expected: f32, got: f32, max_rel_err: &mut f64) -> Result<(), String> {
    if !expected.is_finite() || !got.is_finite() {
        return Err(format!("non-finite f32: expected={}, got={}", expected, got));
    }
    let abs_err = (got as f64 - expected as f64).abs();
    let denom = (expected.abs().max(got.abs()) as f64).max(1e-6);
    let rel_err = abs_err / denom;
    if rel_err > *max_rel_err {
        *max_rel_err = rel_err;
    }
    if abs_err < 1e-4 || rel_err < 1e-3 {
        Ok(())
    } else {
        Err(format!(
            "f32 mismatch: expected={}, got={}, abs_err={:.3e}, rel_err={:.3e}",
            expected, got, abs_err, rel_err
        ))
    }
}

/// Verify a compiled Silica kernel against its in-file `spec` IR kernel across
/// edge lengths `[0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 129]` and `objdump`.
pub fn verify_kernel_against_spec(
    spec: &Kernel,
    compiled: &CompiledKernel,
    kernel: &Kernel,
) -> Result<VerifyReport, String> {
    if spec.params.len() != kernel.params.len() {
        return Err(format!(
            "spec/kernel '{}' param count mismatch: spec has {}, kernel has {}",
            kernel.name,
            spec.params.len(),
            kernel.params.len()
        ));
    }
    for (i, (sp, kp)) in spec.params.iter().zip(kernel.params.iter()).enumerate() {
        if sp.ty != kp.ty {
            return Err(format!(
                "spec/kernel '{}' param {} type mismatch: spec has {}, kernel has {}",
                kernel.name, i, sp.ty, kp.ty
            ));
        }
    }
    if spec.ret_ty != kernel.ret_ty {
        return Err(format!(
            "spec/kernel '{}' return type mismatch: spec has {}, kernel has {}",
            kernel.name, spec.ret_ty, kernel.ret_ty
        ));
    }

    let decoded_insns = verify_disassembly(&compiled.machine_code)?;
    let jit = JitKernel::from_compiled(compiled)?;

    let param_tys: Vec<Type> = kernel.params.iter().map(|p| p.ty).collect();
    let mut rng = Rng(0x5111_CA02_CAFE_BABEu64);
    let mut tested_lengths = Vec::new();
    let mut max_rel_err = 0.0f64;

    let fail_report = |tested: Vec<usize>, max_err: f64, msg: String| VerifyReport {
        kernel_name: kernel.name.clone(),
        tested_lengths: tested,
        all_passed: false,
        max_rel_err: max_err,
        decoded_insns,
        error: Some(msg),
    };

    for &n in EDGE_LENGTHS {
        let cap = (n + 16).next_multiple_of(16);
        let res: Result<(), String> = match (param_tys.as_slice(), kernel.ret_ty) {
            // (PtrF32, PtrF32, I64, F32) -> F32  (e.g., dot_filtered)
            ([Type::PtrF32, Type::PtrF32, Type::I64, Type::F32], Type::F32) => {
                let mut a = AlignedBuf::<f32>::new_zeroed(cap);
                let mut b = AlignedBuf::<f32>::new_zeroed(cap);
                for i in 0..n {
                    a.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                    b.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                }
                let thresh = rng.next_f32_range(-1.0, 1.0);
                let spec_val = eval_kernel(
                    spec,
                    &[
                        Value::I64(a.as_ptr() as usize as i64),
                        Value::I64(b.as_ptr() as usize as i64),
                        Value::I64(n as i64),
                        Value::F32(thresh),
                    ],
                )?;
                let expected = match spec_val {
                    Value::F32(v) => v,
                    other => return Err(format!("spec returned {:?}", other)),
                };
                let f: extern "C" fn(*const f32, *const f32, i64, f32) -> f32 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(a.as_ptr(), b.as_ptr(), n as i64, thresh);
                check_f32_close(expected, got, &mut max_rel_err)
            }

            // (PtrF32, PtrF32, I64, F32, F32) -> F32  (e.g., clamp_weighted_sum)
            ([Type::PtrF32, Type::PtrF32, Type::I64, Type::F32, Type::F32], Type::F32) => {
                let mut a = AlignedBuf::<f32>::new_zeroed(cap);
                let mut b = AlignedBuf::<f32>::new_zeroed(cap);
                for i in 0..n {
                    a.as_mut_slice()[i] = rng.next_f32_range(-4.0, 4.0);
                    b.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                }
                let lo = -1.5f32;
                let hi = 1.5f32;
                let spec_val = eval_kernel(
                    spec,
                    &[
                        Value::I64(a.as_ptr() as usize as i64),
                        Value::I64(b.as_ptr() as usize as i64),
                        Value::I64(n as i64),
                        Value::F32(lo),
                        Value::F32(hi),
                    ],
                )?;
                let expected = match spec_val {
                    Value::F32(v) => v,
                    other => return Err(format!("spec returned {:?}", other)),
                };
                let f: extern "C" fn(*const f32, *const f32, i64, f32, f32) -> f32 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(a.as_ptr(), b.as_ptr(), n as i64, lo, hi);
                check_f32_close(expected, got, &mut max_rel_err)
            }

            // (PtrF32, PtrF32, PtrF32, I64, F32) -> Void  (e.g., saxpy_stream)
            ([Type::PtrF32, Type::PtrF32, Type::PtrF32, Type::I64, Type::F32], Type::Void) => {
                let mut p0_spec = AlignedBuf::<f32>::new_zeroed(cap);
                let mut p1_spec = AlignedBuf::<f32>::new_zeroed(cap);
                let mut p2_spec = AlignedBuf::<f32>::new_zeroed(cap);
                for i in 0..n {
                    p0_spec.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                    p1_spec.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                    p2_spec.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                }
                let mut p0_jit = p0_spec.clone_buf();
                let mut p1_jit = p1_spec.clone_buf();
                let mut p2_jit = p2_spec.clone_buf();
                let alpha = rng.next_f32_range(-2.0, 2.0);

                eval_kernel(
                    spec,
                    &[
                        Value::I64(p0_spec.as_mut_ptr() as usize as i64),
                        Value::I64(p1_spec.as_mut_ptr() as usize as i64),
                        Value::I64(p2_spec.as_mut_ptr() as usize as i64),
                        Value::I64(n as i64),
                        Value::F32(alpha),
                    ],
                )?;
                let f: extern "C" fn(*mut f32, *mut f32, *mut f32, i64, f32) =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                f(
                    p0_jit.as_mut_ptr(),
                    p1_jit.as_mut_ptr(),
                    p2_jit.as_mut_ptr(),
                    n as i64,
                    alpha,
                );

                // Compare every element of every ReadWrite (or unmarked) buffer.
                let spec_bufs = [&p0_spec, &p1_spec, &p2_spec];
                let jit_bufs = [&p0_jit, &p1_jit, &p2_jit];
                let mut cmp_res = Ok(());
                for idx in 0..3 {
                    if kernel.params[idx].access == Some(RegionAccess::ReadOnly) {
                        continue;
                    }
                    let s_sl = spec_bufs[idx].as_slice();
                    let j_sl = jit_bufs[idx].as_slice();
                    for i in 0..n {
                        if let Err(e) = check_f32_close(s_sl[i], j_sl[i], &mut max_rel_err) {
                            cmp_res = Err(format!("param[{}][{}]: {}", idx, i, e));
                            break;
                        }
                    }
                    if cmp_res.is_err() {
                        break;
                    }
                }
                cmp_res
            }

            // (PtrF16, PtrF32, I64) -> F32  (e.g., dot_f16)
            ([Type::PtrF16, Type::PtrF32, Type::I64], Type::F32) => {
                let mut h = AlignedBuf::<u16>::new_zeroed(cap);
                let mut b = AlignedBuf::<f32>::new_zeroed(cap);
                for i in 0..n {
                    h.as_mut_slice()[i] = f32_to_f16(rng.next_f32_range(-3.0, 3.0));
                    b.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                }
                let spec_val = eval_kernel(
                    spec,
                    &[
                        Value::I64(h.as_ptr() as usize as i64),
                        Value::I64(b.as_ptr() as usize as i64),
                        Value::I64(n as i64),
                    ],
                )?;
                let expected = match spec_val {
                    Value::F32(v) => v,
                    other => return Err(format!("spec returned {:?}", other)),
                };
                let f: extern "C" fn(*const u16, *const f32, i64) -> f32 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(h.as_ptr(), b.as_ptr(), n as i64);
                check_f32_close(expected, got, &mut max_rel_err)
            }

            // (PtrU8, PtrI32, I64) -> I64  (e.g., u8_weighted_sum)
            ([Type::PtrU8, Type::PtrI32, Type::I64], Type::I64) => {
                let mut u = AlignedBuf::<u8>::new_zeroed(cap);
                let mut w = AlignedBuf::<i32>::new_zeroed(cap);
                for i in 0..n {
                    u.as_mut_slice()[i] = rng.next_u8();
                    w.as_mut_slice()[i] = rng.next_i32_range(-1000, 1000);
                }
                let spec_val = eval_kernel(
                    spec,
                    &[
                        Value::I64(u.as_ptr() as usize as i64),
                        Value::I64(w.as_ptr() as usize as i64),
                        Value::I64(n as i64),
                    ],
                )?;
                let expected = match spec_val {
                    Value::I64(v) => v,
                    other => return Err(format!("spec returned {:?}", other)),
                };
                let f: extern "C" fn(*const u8, *const i32, i64) -> i64 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(u.as_ptr(), w.as_ptr(), n as i64);
                if got == expected {
                    Ok(())
                } else {
                    Err(format!("i64 mismatch: expected={}, got={}", expected, got))
                }
            }

            // (PtrI32, I64) -> I64
            ([Type::PtrI32, Type::I64], Type::I64) => {
                let mut a = AlignedBuf::<i32>::new_zeroed(cap);
                for i in 0..n {
                    a.as_mut_slice()[i] = rng.next_i32_range(-10_000, 10_000);
                }
                let spec_val = eval_kernel(
                    spec,
                    &[
                        Value::I64(a.as_ptr() as usize as i64),
                        Value::I64(n as i64),
                    ],
                )?;
                let expected = match spec_val {
                    Value::I64(v) => v,
                    other => return Err(format!("spec returned {:?}", other)),
                };
                let f: extern "C" fn(*const i32, i64) -> i64 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(a.as_ptr(), n as i64);
                if got == expected {
                    Ok(())
                } else {
                    Err(format!("i64 mismatch: expected={}, got={}", expected, got))
                }
            }

            // (PtrF32, I64) -> F32
            ([Type::PtrF32, Type::I64], Type::F32) => {
                let mut a = AlignedBuf::<f32>::new_zeroed(cap);
                for i in 0..n {
                    a.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                }
                let spec_val = eval_kernel(
                    spec,
                    &[
                        Value::I64(a.as_ptr() as usize as i64),
                        Value::I64(n as i64),
                    ],
                )?;
                let expected = match spec_val {
                    Value::F32(v) => v,
                    other => return Err(format!("spec returned {:?}", other)),
                };
                let f: extern "C" fn(*const f32, i64) -> f32 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(a.as_ptr(), n as i64);
                check_f32_close(expected, got, &mut max_rel_err)
            }

            // (PtrF32, PtrF32, I64) -> F32
            ([Type::PtrF32, Type::PtrF32, Type::I64], Type::F32) => {
                let mut a = AlignedBuf::<f32>::new_zeroed(cap);
                let mut b = AlignedBuf::<f32>::new_zeroed(cap);
                for i in 0..n {
                    a.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                    b.as_mut_slice()[i] = rng.next_f32_range(-3.0, 3.0);
                }
                let spec_val = eval_kernel(
                    spec,
                    &[
                        Value::I64(a.as_ptr() as usize as i64),
                        Value::I64(b.as_ptr() as usize as i64),
                        Value::I64(n as i64),
                    ],
                )?;
                let expected = match spec_val {
                    Value::F32(v) => v,
                    other => return Err(format!("spec returned {:?}", other)),
                };
                let f: extern "C" fn(*const f32, *const f32, i64) -> f32 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(a.as_ptr(), b.as_ptr(), n as i64);
                check_f32_close(expected, got, &mut max_rel_err)
            }

            // (I64, I64) -> I64
            ([Type::I64, Type::I64], Type::I64) => {
                let x = (n as i64).wrapping_mul(17).wrapping_sub(5);
                let y = (rng.next_u64() as i64) & 0xFFFF;
                let spec_val = eval_kernel(spec, &[Value::I64(x), Value::I64(y)])?;
                let expected = match spec_val {
                    Value::I64(v) => v,
                    other => return Err(format!("spec returned {:?}", other)),
                };
                let f: extern "C" fn(i64, i64) -> i64 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(x, y);
                if got == expected {
                    Ok(())
                } else {
                    Err(format!("i64 mismatch: expected={}, got={}", expected, got))
                }
            }

            (tys, ret) => {
                return Err(format!(
                    "unsupported signature for spec verifier in kernel '{}': ({:?}) -> {}",
                    kernel.name, tys, ret
                ));
            }
        };

        tested_lengths.push(n);
        if let Err(msg) = res {
            return Ok(fail_report(
                tested_lengths,
                max_rel_err,
                format!("n={}: {}", n, msg),
            ));
        }
    }

    Ok(VerifyReport {
        kernel_name: kernel.name.clone(),
        tested_lengths,
        all_passed: true,
        max_rel_err,
        decoded_insns,
        error: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_ieee754_specials_and_roundtrip() {
        // +0.0 and -0.0
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);

        // +inf, -inf, NaN
        assert!(f16_to_f32(0x7c00).is_infinite() && f16_to_f32(0x7c00).is_sign_positive());
        assert!(f16_to_f32(0xfc00).is_infinite() && f16_to_f32(0xfc00).is_sign_negative());
        assert!(f16_to_f32(0x7e01).is_nan());
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16(f32::NEG_INFINITY), 0xfc00);
        assert_ne!(f32_to_f16(f32::NAN) & 0x03ff, 0);
        assert_eq!(f32_to_f16(f32::NAN) & 0x7c00, 0x7c00);

        // Smallest positive subnormal (2^-24) and largest subnormal
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 0x0001);
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(f32_to_f16(1023.0 * 2.0f32.powi(-24)), 0x03ff);

        // Normals: 1.0, -2.0, 65504.0 (max finite f16)
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f32_to_f16(65504.0), 0x7bff);

        // Exact roundtrip for all finite binary16 bit patterns.
        for bits in 0u16..=0xffff {
            if (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0 {
                continue; // skip NaN payload variations
            }
            let f = f16_to_f32(bits);
            let back = f32_to_f16(f);
            assert_eq!(back, bits, "roundtrip failed for f16 0x{:04x} (f32={})", bits, f);
        }
    }
}
