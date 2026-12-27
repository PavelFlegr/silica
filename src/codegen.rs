//! Deterministic x86-64 (AVX2/FMA) code generator, in-memory JIT, and ELF64
//! relocatable object writer for Silica IR.
//!
//! Lowers Silica IR 1:1 to x86-64 machine code using the System V AMD64 ABI,
//! linear-scan register assignments from [`crate::regalloc`], and the zero-dependency
//! VEX/x86-64 emitter in [`crate::x86_enc`].

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use crate::ir::{
    BlockId, CmpOp, Inst, Kernel, PrefetchLevel, RegionAccess, Terminator, Type, VReg,
};
use crate::regalloc::{
    allocate, Location, RegAllocResult, SCRATCH_GPR, SCRATCH_YMM_0, SCRATCH_YMM_1,
};
use crate::x86_enc::{vcmp, Assembler, Cond, Gpr, Label, Mem, Ymm};

/// System V AMD64 integer/pointer argument registers.
const GPR_ARG_REGS: [Gpr; 6] = [Gpr::Rdi, Gpr::Rsi, Gpr::Rdx, Gpr::Rcx, Gpr::R8, Gpr::R9];

/// System V AMD64 floating-point / vector argument registers.
const YMM_ARG_REGS: [Ymm; 8] = [
    Ymm::Ymm0,
    Ymm::Ymm1,
    Ymm::Ymm2,
    Ymm::Ymm3,
    Ymm::Ymm4,
    Ymm::Ymm5,
    Ymm::Ymm6,
    Ymm::Ymm7,
];

/// Compiled machine code and compilation telemetry for a single Silica kernel.
#[derive(Debug, Clone)]
pub struct CompiledKernel {
    pub name: String,
    pub machine_code: Vec<u8>,
    pub regalloc: RegAllocResult,
    pub loop_aligned_32: bool,
    pub compile_time_us: u64,
}

/// Compile a Silica IR [`Kernel`] directly into x86-64 machine code.
pub fn compile_kernel(kernel: &Kernel) -> Result<CompiledKernel, String> {
    let start = Instant::now();
    let regalloc = allocate(kernel);
    let loop_aligned_32 = kernel
        .blocks
        .iter()
        .any(|b| b.is_loop_body && b.align.unwrap_or(0) >= 32);

    let mut cg = Codegen::new(kernel, &regalloc);
    let machine_code = cg.emit_kernel()?;
    let compile_time_us = start.elapsed().as_micros() as u64;

    Ok(CompiledKernel {
        name: kernel.name.clone(),
        machine_code,
        regalloc,
        loop_aligned_32,
        compile_time_us,
    })
}

struct Codegen<'a> {
    kernel: &'a Kernel,
    regalloc: &'a RegAllocResult,
    asm: Assembler,
    block_labels: HashMap<BlockId, Label>,
    frame_adj: i32,
    uses_ymm: bool,
}

impl<'a> Codegen<'a> {
    fn new(kernel: &'a Kernel, regalloc: &'a RegAllocResult) -> Self {
        let mut asm = Assembler::new();
        let mut block_labels = HashMap::with_capacity(kernel.blocks.len());
        for bb in &kernel.blocks {
            block_labels.insert(bb.id, asm.create_label());
        }

        // System V AMD64: `call` pushes an 8-byte return address, so
        // `8 + 8 * callee_saved.len() + frame_adj` must be a multiple of 16
        // and `frame_adj >= regalloc.stack_frame_size`.
        let pushed_bytes = (8 + 8 * regalloc.callee_saved_used.len()) as i32;
        let mut frame_adj = regalloc.stack_frame_size;
        let rem = (pushed_bytes + frame_adj) % 16;
        if rem != 0 {
            frame_adj += 16 - rem;
        }

        let uses_ymm = kernel_uses_ymm(kernel, regalloc);

        Self {
            kernel,
            regalloc,
            asm,
            block_labels,
            frame_adj,
            uses_ymm,
        }
    }

    fn emit_kernel(&mut self) -> Result<Vec<u8>, String> {
        self.emit_prologue()?;

        for (bi, bb) in self.kernel.blocks.iter().enumerate() {
            if let Some(align) = bb.align {
                if align > 1 {
                    self.asm.align_code(align as usize);
                }
            }
            let lbl = self.block_labels[&bb.id];
            self.asm.bind_label(lbl);

            for inst in &bb.insts {
                self.emit_inst(inst)?;
            }

            let next_block = self.kernel.blocks.get(bi + 1).map(|b| b.id);
            self.emit_terminator(&bb.term, next_block)?;
        }

        Ok(std::mem::take(&mut self.asm).finish())
    }

    // -------------------------------------------------------------------------
    // System V AMD64 Prologue, Parallel Param Move, and Epilogue
    // -------------------------------------------------------------------------

    fn emit_prologue(&mut self) -> Result<(), String> {
        for &gpr in &self.regalloc.callee_saved_used {
            self.asm.push(gpr);
        }
        if self.frame_adj > 0 {
            self.asm.sub_ri32(Gpr::Rsp, self.frame_adj);
        }

        let mut gpr_arg_idx = 0usize;
        let mut ymm_arg_idx = 0usize;
        let mut gpr_moves: Vec<(Gpr, Gpr)> = Vec::new();
        let mut ymm_moves: Vec<(Ymm, Ymm, bool)> = Vec::new(); // (src, dst, is_256bit)

        for param in &self.kernel.params {
            let loc = self.vreg_loc(param.vreg)?;
            if param.ty.is_gpr() {
                let src = *GPR_ARG_REGS.get(gpr_arg_idx).ok_or_else(|| {
                    format!(
                        "kernel '{}': more than {} GPR parameters are not supported",
                        self.kernel.name,
                        GPR_ARG_REGS.len()
                    )
                })?;
                gpr_arg_idx += 1;
                match loc {
                    Location::Gpr(dst) => {
                        if src != dst {
                            gpr_moves.push((src, dst));
                        }
                    }
                    Location::SpillGpr(off) => {
                        // Store spilled params before register-to-register shuffles
                        // so incoming argument registers are not yet clobbered.
                        self.asm.store_spill_gpr(off, src);
                    }
                    other => {
                        return Err(format!(
                            "parameter '{}' has GPR type {} but non-GPR location {:?}",
                            param.name, param.ty, other
                        ));
                    }
                }
            } else if param.ty.is_vec() {
                let src = *YMM_ARG_REGS.get(ymm_arg_idx).ok_or_else(|| {
                    format!(
                        "kernel '{}': more than {} vector/float parameters are not supported",
                        self.kernel.name,
                        YMM_ARG_REGS.len()
                    )
                })?;
                ymm_arg_idx += 1;
                let is_256 = param.ty != Type::F32;
                match loc {
                    Location::Ymm(dst) => {
                        if src != dst {
                            ymm_moves.push((src, dst, is_256));
                        }
                    }
                    Location::SpillYmm(off) => {
                        self.asm.store_spill_ymm(off, src);
                    }
                    other => {
                        return Err(format!(
                            "parameter '{}' has vector type {} but non-vector location {:?}",
                            param.name, param.ty, other
                        ));
                    }
                }
            }
        }

        self.emit_parallel_gpr_moves(gpr_moves);
        self.emit_parallel_ymm_moves(ymm_moves);
        Ok(())
    }

    /// Resolve an arbitrary set of parallel `(src, dst)` GPR moves without
    /// clobbering live sources, breaking cycles through `SCRATCH_GPR`.
    fn emit_parallel_gpr_moves(&mut self, mut moves: Vec<(Gpr, Gpr)>) {
        while !moves.is_empty() {
            if let Some(pos) = moves
                .iter()
                .position(|&(_, dst)| !moves.iter().any(|&(src, _)| src == dst))
            {
                let (src, dst) = moves.swap_remove(pos);
                self.asm.mov_rr(dst, src);
            } else {
                // Remaining moves form one or more cycles; break the first cycle.
                let cycle_src = moves[0].0;
                self.asm.mov_rr(SCRATCH_GPR, cycle_src);
                for mv in &mut moves {
                    if mv.0 == cycle_src {
                        mv.0 = SCRATCH_GPR;
                    }
                }
            }
        }
    }

    /// Resolve an arbitrary set of parallel `(src, dst, is_256)` YMM/XMM moves
    /// without clobbering live sources, breaking cycles through `SCRATCH_YMM_0`.
    fn emit_parallel_ymm_moves(&mut self, mut moves: Vec<(Ymm, Ymm, bool)>) {
        while !moves.is_empty() {
            if let Some(pos) = moves
                .iter()
                .position(|&(_, dst, _)| !moves.iter().any(|&(src, _, _)| src == dst))
            {
                let (src, dst, is_256) = moves.swap_remove(pos);
                self.emit_vec_mov(dst, src, is_256);
            } else {
                let (cycle_src, _, is_256) = moves[0];
                self.emit_vec_mov(SCRATCH_YMM_0, cycle_src, is_256);
                for mv in &mut moves {
                    if mv.0 == cycle_src {
                        mv.0 = SCRATCH_YMM_0;
                    }
                }
            }
        }
    }

    fn emit_epilogue(&mut self, ret_val: Option<VReg>) -> Result<(), String> {
        if let Some(v) = ret_val {
            let ty = self.vreg_ty(v)?;
            let loc = self.vreg_loc(v)?;
            if ty.is_gpr() {
                match loc {
                    Location::Gpr(r) => {
                        if r != Gpr::Rax {
                            self.asm.mov_rr(Gpr::Rax, r);
                        }
                    }
                    Location::SpillGpr(off) => {
                        self.asm.load_spill_gpr(Gpr::Rax, off);
                    }
                    other => {
                        return Err(format!(
                            "return value {} has GPR type {} but location {:?}",
                            v, ty, other
                        ));
                    }
                }
            } else if ty.is_vec() {
                let is_256 = ty != Type::F32;
                match loc {
                    Location::Ymm(r) => {
                        if r != Ymm::Ymm0 {
                            self.emit_vec_mov(Ymm::Ymm0, r, is_256);
                        }
                    }
                    Location::SpillYmm(off) => {
                        if is_256 {
                            self.asm.load_spill_ymm(Ymm::Ymm0, off);
                        } else {
                            self.asm.vmovss_rm(Ymm::Ymm0, Mem::base_disp(Gpr::Rsp, off));
                        }
                    }
                    other => {
                        return Err(format!(
                            "return value {} has vector type {} but location {:?}",
                            v, ty, other
                        ));
                    }
                }
            }
        }

        // Emit vzeroupper when 256-bit YMM state was touched, unless the kernel
        // itself returns a 256-bit vector in Ymm0.
        if self.uses_ymm
            && !matches!(
                self.kernel.ret_ty,
                Type::Vec8F | Type::Vec8I32 | Type::Mask8
            )
        {
            self.asm.vzeroupper();
        }

        if self.frame_adj > 0 {
            self.asm.add_ri32(Gpr::Rsp, self.frame_adj);
        }
        for &gpr in self.regalloc.callee_saved_used.iter().rev() {
            self.asm.pop(gpr);
        }
        self.asm.ret();
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Location & Operand Helpers
    // -------------------------------------------------------------------------

    #[inline]
    fn vreg_loc(&self, v: VReg) -> Result<Location, String> {
        self.regalloc
            .locations
            .get(v.0 as usize)
            .copied()
            .ok_or_else(|| format!("vreg {} out of bounds", v))
    }

    #[inline]
    fn vreg_ty(&self, v: VReg) -> Result<Type, String> {
        self.kernel
            .vreg_types
            .get(v.0 as usize)
            .copied()
            .ok_or_else(|| format!("vreg {} type out of bounds", v))
    }

    fn emit_vec_mov(&mut self, dst: Ymm, src: Ymm, is_256: bool) {
        if dst == src {
            return;
        }
        if is_256 {
            self.asm.vmovaps_ymm_rr(dst, src);
        } else {
            self.asm.vmovaps_xmm_rr(dst, src);
        }
    }

    fn load_gpr(&mut self, v: VReg, scratch: Gpr) -> Result<Gpr, String> {
        match self.vreg_loc(v)? {
            Location::Gpr(r) => Ok(r),
            Location::SpillGpr(off) => {
                self.asm.load_spill_gpr(scratch, off);
                Ok(scratch)
            }
            other => Err(format!("expected GPR location for {}, got {:?}", v, other)),
        }
    }

    fn store_gpr(&mut self, v: VReg, src: Gpr) -> Result<(), String> {
        match self.vreg_loc(v)? {
            Location::Gpr(r) => {
                if r != src {
                    self.asm.mov_rr(r, src);
                }
                Ok(())
            }
            Location::SpillGpr(off) => {
                self.asm.store_spill_gpr(off, src);
                Ok(())
            }
            other => Err(format!("expected GPR location for {}, got {:?}", v, other)),
        }
    }

    fn dst_gpr(&self, v: VReg) -> Result<(Gpr, Option<i32>), String> {
        match self.vreg_loc(v)? {
            Location::Gpr(r) => Ok((r, None)),
            Location::SpillGpr(off) => Ok((SCRATCH_GPR, Some(off))),
            other => Err(format!("expected GPR location for {}, got {:?}", v, other)),
        }
    }

    fn load_ymm(&mut self, v: VReg, scratch: Ymm) -> Result<Ymm, String> {
        match self.vreg_loc(v)? {
            Location::Ymm(r) => Ok(r),
            Location::SpillYmm(off) => {
                self.asm.load_spill_ymm(scratch, off);
                Ok(scratch)
            }
            other => Err(format!("expected YMM location for {}, got {:?}", v, other)),
        }
    }

    fn store_ymm(&mut self, v: VReg, src: Ymm, is_256: bool) -> Result<(), String> {
        match self.vreg_loc(v)? {
            Location::Ymm(r) => {
                self.emit_vec_mov(r, src, is_256);
                Ok(())
            }
            Location::SpillYmm(off) => {
                self.asm.store_spill_ymm(off, src);
                Ok(())
            }
            other => Err(format!("expected YMM location for {}, got {:?}", v, other)),
        }
    }

    fn dst_ymm(&self, v: VReg) -> Result<(Ymm, Option<i32>), String> {
        match self.vreg_loc(v)? {
            Location::Ymm(r) => Ok((r, None)),
            Location::SpillYmm(off) => Ok((SCRATCH_YMM_0, Some(off))),
            other => Err(format!("expected YMM location for {}, got {:?}", v, other)),
        }
    }

    /// Resolve `[base + index * scale + disp]` into a [`Mem`] operand, handling
    /// spilled `base`, spilled `index`, or both spilled cleanly.
    fn resolve_mem(
        &mut self,
        base: VReg,
        index: Option<VReg>,
        scale: u8,
        disp: i32,
    ) -> Result<Mem, String> {
        let base_loc = self.vreg_loc(base)?;
        let idx_loc = match index {
            Some(i) => Some(self.vreg_loc(i)?),
            None => None,
        };

        match (base_loc, idx_loc) {
            (Location::Gpr(b), None) => Ok(Mem::base_disp(b, disp)),
            (Location::SpillGpr(b_off), None) => {
                self.asm.load_spill_gpr(SCRATCH_GPR, b_off);
                Ok(Mem::base_disp(SCRATCH_GPR, disp))
            }
            (Location::Gpr(b), Some(Location::Gpr(i))) => Ok(Mem::sib(b, i, scale, disp)),
            (Location::SpillGpr(b_off), Some(Location::Gpr(i))) => {
                self.asm.load_spill_gpr(SCRATCH_GPR, b_off);
                Ok(Mem::sib(SCRATCH_GPR, i, scale, disp))
            }
            (Location::Gpr(b), Some(Location::SpillGpr(i_off))) => {
                self.asm.load_spill_gpr(SCRATCH_GPR, i_off);
                Ok(Mem::sib(b, SCRATCH_GPR, scale, disp))
            }
            (Location::SpillGpr(b_off), Some(Location::SpillGpr(i_off))) => {
                // Both base and index are spilled: materialize `base + index*scale`
                // in SCRATCH_GPR while preserving Rax across the stack push.
                self.asm.load_spill_gpr(SCRATCH_GPR, i_off);
                if scale > 1 {
                    self.asm.shl_ri8(SCRATCH_GPR, scale.trailing_zeros() as u8);
                }
                self.asm.push(Gpr::Rax);
                self.asm.load_spill_gpr(Gpr::Rax, b_off + 8);
                self.asm.add_rr(SCRATCH_GPR, Gpr::Rax);
                self.asm.pop(Gpr::Rax);
                Ok(Mem::base_disp(SCRATCH_GPR, disp))
            }
            (b, i) => Err(format!(
                "invalid memory operand locations: base={:?}, index={:?}",
                b, i
            )),
        }
    }

    // -------------------------------------------------------------------------
    // Instruction Lowering
    // -------------------------------------------------------------------------

    fn emit_inst(&mut self, inst: &Inst) -> Result<(), String> {
        match *inst {
            Inst::ConstI64 { dst, val } => {
                let (d, spill) = self.dst_gpr(dst)?;
                if val == 0 {
                    self.asm.xor_rr(d, d);
                } else if let Ok(imm32) = i32::try_from(val) {
                    self.asm.mov_ri32_sext(d, imm32);
                } else {
                    self.asm.mov_ri64(d, val);
                }
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::ConstF32 { dst, val } => {
                let bits = val.to_bits() as i32;
                if bits == 0 {
                    self.asm.xor_rr(SCRATCH_GPR, SCRATCH_GPR);
                } else {
                    self.asm.mov_ri32_sext(SCRATCH_GPR, bits);
                }
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vmovd_xmm_gpr(d, SCRATCH_GPR);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Mov { dst, src } => {
                let ty = self.vreg_ty(dst)?;
                if ty.is_gpr() {
                    let s = self.load_gpr(src, SCRATCH_GPR)?;
                    self.store_gpr(dst, s)?;
                } else if ty.is_vec() {
                    let is_256 = ty != Type::F32;
                    let s = self.load_ymm(src, SCRATCH_YMM_0)?;
                    self.store_ymm(dst, s, is_256)?;
                }
            }

            Inst::AddI64 { dst, a, b } => {
                self.emit_binop_gpr(dst, a, b, true, Assembler::add_rr)?;
            }

            Inst::SubI64 { dst, a, b } => {
                self.emit_binop_gpr(dst, a, b, false, Assembler::sub_rr)?;
            }

            Inst::MulI64 { dst, a, b } => {
                self.emit_binop_gpr(dst, a, b, true, Assembler::imul_rr)?;
            }

            Inst::AndI64 { dst, a, b } => {
                self.emit_binop_gpr(dst, a, b, true, Assembler::and_rr)?;
            }

            Inst::OrI64 { dst, a, b } => {
                self.emit_binop_gpr(dst, a, b, true, Assembler::or_rr)?;
            }

            Inst::XorI64 { dst, a, b } => {
                self.emit_binop_gpr(dst, a, b, true, Assembler::xor_rr)?;
            }

            Inst::ShlI64 { dst, a, imm } => {
                let (d, spill) = self.dst_gpr(dst)?;
                let ra = self.load_gpr(a, d)?;
                if d != ra {
                    self.asm.mov_rr(d, ra);
                }
                self.asm.shl_ri8(d, imm);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::ShrI64 { dst, a, imm } => {
                let (d, spill) = self.dst_gpr(dst)?;
                let ra = self.load_gpr(a, d)?;
                if d != ra {
                    self.asm.mov_rr(d, ra);
                }
                self.asm.shr_ri8(d, imm);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::SarI64 { dst, a, imm } => {
                let (d, spill) = self.dst_gpr(dst)?;
                let ra = self.load_gpr(a, d)?;
                if d != ra {
                    self.asm.mov_rr(d, ra);
                }
                self.asm.sar_ri8(d, imm);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::AddImmI64 { dst, a, imm } => {
                let (d, spill) = self.dst_gpr(dst)?;
                let ra = self.load_gpr(a, d)?;
                if d != ra {
                    self.asm.mov_rr(d, ra);
                }
                if imm != 0 {
                    self.asm.add_ri32(d, imm);
                }
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::AndImmI64 { dst, a, imm } => {
                let (d, spill) = self.dst_gpr(dst)?;
                let ra = self.load_gpr(a, d)?;
                if d != ra {
                    self.asm.mov_rr(d, ra);
                }
                self.asm.and_ri32(d, imm);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::PopcntI64 { dst, a } => {
                let (d, spill) = self.dst_gpr(dst)?;
                let ra = self.load_gpr(a, d)?;
                self.asm.popcnt_rr(d, ra);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::TzcntI64 { dst, a } => {
                let (d, spill) = self.dst_gpr(dst)?;
                let ra = self.load_gpr(a, d)?;
                self.asm.tzcnt_rr(d, ra);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::SelectI64 {
                dst,
                op,
                lhs,
                rhs,
                if_true,
                if_false,
            } => {
                self.emit_select_i64(dst, op, lhs, rhs, if_true, if_false)?;
            }

            Inst::AddF32 { dst, a, b } => {
                self.emit_binop_vec(dst, a, b, Assembler::vaddss)?;
            }
            Inst::SubF32 { dst, a, b } => {
                self.emit_binop_vec(dst, a, b, Assembler::vsubss)?;
            }
            Inst::MulF32 { dst, a, b } => {
                self.emit_binop_vec(dst, a, b, Assembler::vmulss)?;
            }
            Inst::FmaF32 { dst, a, b, c } => {
                self.emit_fma(dst, a, b, c, false)?;
            }

            Inst::I64ToF32 { dst, a } => {
                let ra = self.load_gpr(a, SCRATCH_GPR)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vcvtsi2ss_gpr(d, ra);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::SelectF32 {
                dst,
                op,
                lhs,
                rhs,
                if_true,
                if_false,
            } => {
                self.emit_select_f32(dst, op, lhs, rhs, if_true, if_false)?;
            }

            Inst::LoadF32 {
                dst,
                base,
                index,
                scale,
                disp,
            } => {
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vmovss_rm(d, mem);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::StoreF32 {
                base,
                index,
                scale,
                disp,
                val,
            } => {
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let rv = self.load_ymm(val, SCRATCH_YMM_0)?;
                self.asm.vmovss_mr(mem, rv);
            }

            Inst::LoadI64 {
                dst,
                base,
                index,
                scale,
                disp,
            } => {
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let (d, spill) = self.dst_gpr(dst)?;
                self.asm.mov_rm(d, mem);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::StoreI64 {
                base,
                index,
                scale,
                disp,
                val,
            } => {
                self.emit_store_gpr(base, index, scale, disp, val, Assembler::mov_mr, "StoreI64")?;
            }

            Inst::LoadI32 {
                dst,
                base,
                index,
                scale,
                disp,
            } => {
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let (d, spill) = self.dst_gpr(dst)?;
                self.asm.movsxd_rm(d, mem);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::StoreI32 {
                base,
                index,
                scale,
                disp,
                val,
            } => {
                self.emit_store_gpr(
                    base,
                    index,
                    scale,
                    disp,
                    val,
                    Assembler::mov_mr32,
                    "StoreI32",
                )?;
            }

            Inst::LoadU8 {
                dst,
                base,
                index,
                scale,
                disp,
            } => {
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let (d, spill) = self.dst_gpr(dst)?;
                self.asm.movzx_rm8(d, mem);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }

            Inst::StoreU8 {
                base,
                index,
                scale,
                disp,
                val,
            } => {
                self.emit_store_gpr(base, index, scale, disp, val, Assembler::mov_mr8, "StoreU8")?;
            }

            Inst::LoadF16 {
                dst,
                base,
                index,
                scale,
                disp,
            } => {
                let mem = self.resolve_mem(base, index, scale, disp)?;
                // Load exactly 16 bits into SCRATCH_GPR before converting so we
                // never over-read past the end of a tight f16 buffer.
                self.asm.movzx_rm16(SCRATCH_GPR, mem);
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vmovd_xmm_gpr(d, SCRATCH_GPR);
                self.asm.vcvtph2ps_xmm_rr(d, d);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Prefetch {
                level,
                base,
                index,
                scale,
                disp,
            } => {
                let mem = self.resolve_mem(base, index, scale, disp)?;
                match level {
                    PrefetchLevel::L1 => self.asm.prefetch_t0(mem),
                    PrefetchLevel::L2 => self.asm.prefetch_t1(mem),
                    PrefetchLevel::Nta => self.asm.prefetch_nta(mem),
                }
            }

            Inst::Sfence => {
                self.asm.sfence();
            }

            Inst::Splat8 { dst, scalar } => {
                self.uses_ymm = true;
                let rs = self.load_ymm(scalar, SCRATCH_YMM_0)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vbroadcastss_ymm_xmm(d, rs);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Zero8 { dst } => {
                self.uses_ymm = true;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vxorps_ymm(d, d, d);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Load8 {
                dst,
                base,
                index,
                scale,
                disp,
                aligned,
            } => {
                self.uses_ymm = true;
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let (d, spill) = self.dst_ymm(dst)?;
                if aligned {
                    self.asm.vmovaps_ymm_rm(d, mem);
                } else {
                    self.asm.vmovups_ymm_rm(d, mem);
                }
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Load8F16ToF32 {
                dst,
                base,
                index,
                scale,
                disp,
            } => {
                self.uses_ymm = true;
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vcvtph2ps_ymm_rm(d, mem);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Store8 {
                base,
                index,
                scale,
                disp,
                val,
                aligned,
            } => {
                self.uses_ymm = true;
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let rv = self.load_ymm(val, SCRATCH_YMM_0)?;
                if aligned {
                    self.asm.vmovaps_ymm_mr(mem, rv);
                } else {
                    self.asm.vmovups_ymm_mr(mem, rv);
                }
            }

            Inst::Store8Stream {
                base,
                index,
                scale,
                disp,
                val,
            } => {
                self.uses_ymm = true;
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let rv = self.load_ymm(val, SCRATCH_YMM_0)?;
                self.asm.vmovntps_ymm_mr(mem, rv);
            }

            Inst::VAdd8 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vaddps_ymm)?;
            }
            Inst::VSub8 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vsubps_ymm)?;
            }
            Inst::VMul8 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vmulps_ymm)?;
            }
            Inst::VFma8 { dst, a, b, c } => {
                self.uses_ymm = true;
                self.emit_fma(dst, a, b, c, true)?;
            }
            Inst::VMax8 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vmaxps_ymm)?;
            }
            Inst::VMin8 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vminps_ymm)?;
            }

            Inst::VSqrt8 { dst, a } => {
                self.uses_ymm = true;
                let ra = self.load_ymm(a, SCRATCH_YMM_0)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vsqrtps_ymm(d, ra);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::VRsqrt8 { dst, a } => {
                self.uses_ymm = true;
                let ra = self.load_ymm(a, SCRATCH_YMM_0)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vrsqrtps_ymm(d, ra);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::VPerm8 { dst, indices, src } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, indices, src, Assembler::vpermps_ymm)?;
            }

            Inst::VCmp8 { dst, op, a, b } => {
                self.uses_ymm = true;
                let ra = self.load_ymm(a, SCRATCH_YMM_0)?;
                let rb = self.load_ymm(b, SCRATCH_YMM_1)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vcmpps_ymm(d, ra, rb, cmp_to_vcmp(op));
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::VSelect8 {
                dst,
                mask,
                if_true,
                if_false,
            } => {
                self.uses_ymm = true;
                self.emit_vselect8(dst, mask, if_true, if_false)?;
            }

            Inst::VReduceAdd8 { dst, src } => {
                self.uses_ymm = true;
                let rs = self.load_ymm(src, SCRATCH_YMM_1)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vextractf128(SCRATCH_YMM_0, rs, 1);
                self.asm.vaddps_xmm(SCRATCH_YMM_0, rs, SCRATCH_YMM_0);
                self.asm.vhaddps_xmm(SCRATCH_YMM_0, SCRATCH_YMM_0, SCRATCH_YMM_0);
                self.asm.vhaddps_xmm(d, SCRATCH_YMM_0, SCRATCH_YMM_0);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Zero8I32 { dst } => {
                self.uses_ymm = true;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vpxor_ymm(d, d, d);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Splat8I32 { dst, scalar } => {
                self.uses_ymm = true;
                let rs = self.load_gpr(scalar, SCRATCH_GPR)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vmovd_xmm_gpr(d, rs);
                self.asm.vpbroadcastd_ymm_xmm(d, d);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Load8I32 {
                dst,
                base,
                index,
                scale,
                disp,
                aligned,
            } => {
                self.uses_ymm = true;
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let (d, spill) = self.dst_ymm(dst)?;
                if aligned {
                    self.asm.vmovdqa_ymm_rm(d, mem);
                } else {
                    self.asm.vmovdqu_ymm_rm(d, mem);
                }
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Load8U8ToI32 {
                dst,
                base,
                index,
                scale,
                disp,
            } => {
                self.uses_ymm = true;
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vpmovzxbd_ymm_rm(d, mem);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::Store8I32 {
                base,
                index,
                scale,
                disp,
                val,
                aligned,
            } => {
                self.uses_ymm = true;
                let mem = self.resolve_mem(base, index, scale, disp)?;
                let rv = self.load_ymm(val, SCRATCH_YMM_0)?;
                if aligned {
                    self.asm.vmovdqa_ymm_mr(mem, rv);
                } else {
                    self.asm.vmovdqu_ymm_mr(mem, rv);
                }
            }

            Inst::VAdd8I32 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vpaddd_ymm)?;
            }
            Inst::VSub8I32 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vpsubd_ymm)?;
            }
            Inst::VMul8I32 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vpmulld_ymm)?;
            }
            Inst::VMax8I32 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vpmaxsd_ymm)?;
            }
            Inst::VMin8I32 { dst, a, b } => {
                self.uses_ymm = true;
                self.emit_binop_vec(dst, a, b, Assembler::vpminsd_ymm)?;
            }

            Inst::VCvtI32ToF32 { dst, src } => {
                self.uses_ymm = true;
                let rs = self.load_ymm(src, SCRATCH_YMM_0)?;
                let (d, spill) = self.dst_ymm(dst)?;
                self.asm.vcvtdq2ps_ymm(d, rs);
                if let Some(off) = spill {
                    self.asm.store_spill_ymm(off, d);
                }
            }

            Inst::VReduceAdd8I32 { dst, src } => {
                self.uses_ymm = true;
                let rs = self.load_ymm(src, SCRATCH_YMM_1)?;
                let (d, spill) = self.dst_gpr(dst)?;
                self.asm.vextracti128(SCRATCH_YMM_0, rs, 1);
                self.asm.vpaddd_xmm(SCRATCH_YMM_0, rs, SCRATCH_YMM_0);
                self.asm.vphaddd_xmm(SCRATCH_YMM_0, SCRATCH_YMM_0, SCRATCH_YMM_0);
                self.asm.vphaddd_xmm(SCRATCH_YMM_0, SCRATCH_YMM_0, SCRATCH_YMM_0);
                self.asm.vmovd_gpr_xmm(d, SCRATCH_YMM_0);
                self.asm.movsxd_rr(d, d);
                if let Some(off) = spill {
                    self.asm.store_spill_gpr(off, d);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_store_gpr(
        &mut self,
        base: VReg,
        index: Option<VReg>,
        scale: u8,
        disp: i32,
        val: VReg,
        op: fn(&mut Assembler, Mem, Gpr),
        name: &str,
    ) -> Result<(), String> {
        let mem = self.resolve_mem(base, index, scale, disp)?;
        match self.vreg_loc(val)? {
            Location::Gpr(rv) => op(&mut self.asm, mem, rv),
            Location::SpillGpr(val_off) => {
                let mem_uses_scratch = mem.base == SCRATCH_GPR
                    || matches!(mem.index, Some((i, _)) if i == SCRATCH_GPR);
                if !mem_uses_scratch {
                    self.asm.load_spill_gpr(SCRATCH_GPR, val_off);
                    op(&mut self.asm, mem, SCRATCH_GPR);
                } else {
                    let tmp = pick_unused_gpr(&[
                        Some(mem.base),
                        mem.index.map(|(i, _)| i),
                    ]);
                    self.asm.push(tmp);
                    self.asm.load_spill_gpr(tmp, val_off + 8);
                    op(&mut self.asm, mem, tmp);
                    self.asm.pop(tmp);
                }
            }
            other => {
                return Err(format!("{} val {} has non-GPR location {:?}", name, val, other));
            }
        }
        Ok(())
    }

    fn emit_binop_gpr(
        &mut self,
        dst: VReg,
        a: VReg,
        b: VReg,
        commutative: bool,
        op: fn(&mut Assembler, Gpr, Gpr),
    ) -> Result<(), String> {
        let (d, spill) = self.dst_gpr(dst)?;
        let loc_a = self.vreg_loc(a)?;
        let loc_b = self.vreg_loc(b)?;

        match (loc_a, loc_b) {
            (Location::Gpr(ra), Location::Gpr(rb)) => {
                if d == ra {
                    op(&mut self.asm, d, rb);
                } else if d == rb && commutative {
                    op(&mut self.asm, d, ra);
                } else if d == rb {
                    // Non-commutative (e.g. SubI64) where dst aliases b:
                    // compute in SCRATCH_GPR so rb is not clobbered before use.
                    self.asm.mov_rr(SCRATCH_GPR, ra);
                    op(&mut self.asm, SCRATCH_GPR, rb);
                    self.asm.mov_rr(d, SCRATCH_GPR);
                } else {
                    self.asm.mov_rr(d, ra);
                    op(&mut self.asm, d, rb);
                }
            }
            (Location::SpillGpr(a_off), Location::Gpr(rb)) => {
                if d == rb {
                    if commutative {
                        self.asm.load_spill_gpr(SCRATCH_GPR, a_off);
                        op(&mut self.asm, d, SCRATCH_GPR);
                    } else {
                        self.asm.load_spill_gpr(SCRATCH_GPR, a_off);
                        op(&mut self.asm, SCRATCH_GPR, rb);
                        self.asm.mov_rr(d, SCRATCH_GPR);
                    }
                } else {
                    self.asm.load_spill_gpr(d, a_off);
                    op(&mut self.asm, d, rb);
                }
            }
            (Location::Gpr(ra), Location::SpillGpr(b_off)) => {
                if d == SCRATCH_GPR {
                    // dst is also spilled, so d == SCRATCH_GPR; avoid clobbering.
                    self.asm.mov_rr(SCRATCH_GPR, ra);
                    let tmp = pick_unused_gpr(&[Some(ra)]);
                    self.asm.push(tmp);
                    self.asm.load_spill_gpr(tmp, b_off + 8);
                    op(&mut self.asm, SCRATCH_GPR, tmp);
                    self.asm.pop(tmp);
                } else {
                    if d != ra {
                        self.asm.mov_rr(d, ra);
                    }
                    self.asm.load_spill_gpr(SCRATCH_GPR, b_off);
                    op(&mut self.asm, d, SCRATCH_GPR);
                }
            }
            (Location::SpillGpr(a_off), Location::SpillGpr(b_off)) => {
                if d != SCRATCH_GPR {
                    self.asm.load_spill_gpr(d, a_off);
                    self.asm.load_spill_gpr(SCRATCH_GPR, b_off);
                    op(&mut self.asm, d, SCRATCH_GPR);
                } else {
                    self.asm.load_spill_gpr(SCRATCH_GPR, a_off);
                    self.asm.push(Gpr::Rax);
                    self.asm.load_spill_gpr(Gpr::Rax, b_off + 8);
                    op(&mut self.asm, SCRATCH_GPR, Gpr::Rax);
                    self.asm.pop(Gpr::Rax);
                }
            }
            _ => {
                return Err(format!(
                    "expected GPR operands for binary op, got {:?} and {:?}",
                    loc_a, loc_b
                ));
            }
        }

        if let Some(off) = spill {
            self.asm.store_spill_gpr(off, d);
        }
        Ok(())
    }

    fn emit_binop_vec(
        &mut self,
        dst: VReg,
        a: VReg,
        b: VReg,
        op: fn(&mut Assembler, Ymm, Ymm, Ymm),
    ) -> Result<(), String> {
        let ra = self.load_ymm(a, SCRATCH_YMM_0)?;
        let rb = self.load_ymm(b, SCRATCH_YMM_1)?;
        let (d, spill) = self.dst_ymm(dst)?;
        op(&mut self.asm, d, ra, rb);
        if let Some(off) = spill {
            self.asm.store_spill_ymm(off, d);
        }
        Ok(())
    }

    /// Emit `dst = a * b + c` using `vfmadd231ss` or `vfmadd231ps_ymm` without
    /// ever clobbering `a` or `b` when `dst` aliases them.
    fn emit_fma(
        &mut self,
        dst: VReg,
        a: VReg,
        b: VReg,
        c: VReg,
        is_256: bool,
    ) -> Result<(), String> {
        let loc_d = self.vreg_loc(dst)?;
        let loc_a = self.vreg_loc(a)?;
        let loc_b = self.vreg_loc(b)?;
        let loc_c = self.vreg_loc(c)?;

        let fma_op: fn(&mut Assembler, Ymm, Ymm, Ymm) = if is_256 {
            Assembler::vfmadd231ps_ymm
        } else {
            Assembler::vfmadd231ss
        };

        match loc_d {
            Location::Ymm(d) => {
                if loc_c == Location::Ymm(d) {
                    // `d` already holds `c`; vfmadd231 reads all three operands
                    // before writing `d`, so aliasing with `a` or `b` is safe.
                    let ra = self.load_ymm(a, SCRATCH_YMM_0)?;
                    let rb = self.load_ymm(b, SCRATCH_YMM_1)?;
                    fma_op(&mut self.asm, d, ra, rb);
                } else if loc_a == Location::Ymm(d) || loc_b == Location::Ymm(d) {
                    // `d` aliases `a` or `b` (and not `c`): compute into SCRATCH_YMM_0
                    // so `a` and `b` stay intact. Since at least one of `a`/`b` is in
                    // `d`, at most one needs SCRATCH_YMM_1.
                    match loc_c {
                        Location::Ymm(rc) => self.emit_vec_mov(SCRATCH_YMM_0, rc, is_256),
                        Location::SpillYmm(off) => self.asm.load_spill_ymm(SCRATCH_YMM_0, off),
                        other => return Err(format!("expected YMM for FMA c, got {:?}", other)),
                    }
                    let ra = self.load_ymm(a, SCRATCH_YMM_1)?;
                    let rb = self.load_ymm(b, SCRATCH_YMM_1)?;
                    fma_op(&mut self.asm, SCRATCH_YMM_0, ra, rb);
                    self.emit_vec_mov(d, SCRATCH_YMM_0, is_256);
                } else {
                    // `d` does not alias `a` or `b`: load `c` into `d`, then FMA in place.
                    match loc_c {
                        Location::Ymm(rc) => self.emit_vec_mov(d, rc, is_256),
                        Location::SpillYmm(off) => self.asm.load_spill_ymm(d, off),
                        other => return Err(format!("expected YMM for FMA c, got {:?}", other)),
                    }
                    let ra = self.load_ymm(a, SCRATCH_YMM_0)?;
                    let rb = self.load_ymm(b, SCRATCH_YMM_1)?;
                    fma_op(&mut self.asm, d, ra, rb);
                }
            }
            Location::SpillYmm(dst_off) => {
                // If both `a` and `b` are spilled, temporarily borrow Ymm0 on the stack
                // so all three operands can be resident for exact FMA semantics.
                if matches!(loc_a, Location::SpillYmm(_)) && matches!(loc_b, Location::SpillYmm(_)) {
                    self.asm.sub_ri32(Gpr::Rsp, 32);
                    self.asm.store_spill_ymm(0, Ymm::Ymm0);
                    match loc_c {
                        Location::Ymm(rc) => self.emit_vec_mov(Ymm::Ymm0, rc, is_256),
                        Location::SpillYmm(off) => self.asm.load_spill_ymm(Ymm::Ymm0, off + 32),
                        other => return Err(format!("expected YMM for FMA c, got {:?}", other)),
                    }
                    if let Location::SpillYmm(a_off) = loc_a {
                        self.asm.load_spill_ymm(SCRATCH_YMM_0, a_off + 32);
                    }
                    if let Location::SpillYmm(b_off) = loc_b {
                        self.asm.load_spill_ymm(SCRATCH_YMM_1, b_off + 32);
                    }
                    fma_op(&mut self.asm, Ymm::Ymm0, SCRATCH_YMM_0, SCRATCH_YMM_1);
                    self.asm.store_spill_ymm(dst_off + 32, Ymm::Ymm0);
                    self.asm.load_spill_ymm(Ymm::Ymm0, 0);
                    self.asm.add_ri32(Gpr::Rsp, 32);
                } else {
                    match loc_c {
                        Location::Ymm(rc) => self.emit_vec_mov(SCRATCH_YMM_0, rc, is_256),
                        Location::SpillYmm(off) => self.asm.load_spill_ymm(SCRATCH_YMM_0, off),
                        other => return Err(format!("expected YMM for FMA c, got {:?}", other)),
                    }
                    let ra = self.load_ymm(a, SCRATCH_YMM_1)?;
                    let rb = self.load_ymm(b, SCRATCH_YMM_1)?;
                    fma_op(&mut self.asm, SCRATCH_YMM_0, ra, rb);
                    self.asm.store_spill_ymm(dst_off, SCRATCH_YMM_0);
                }
            }
            other => return Err(format!("expected YMM location for FMA dst, got {:?}", other)),
        }
        Ok(())
    }

    fn emit_cmp_i64(&mut self, lhs: VReg, rhs: VReg) -> Result<(), String> {
        let loc_l = self.vreg_loc(lhs)?;
        let loc_r = self.vreg_loc(rhs)?;
        match (loc_l, loc_r) {
            (Location::Gpr(rl), Location::Gpr(rr)) => self.asm.cmp_rr(rl, rr),
            (Location::SpillGpr(l_off), Location::Gpr(rr)) => {
                self.asm.load_spill_gpr(SCRATCH_GPR, l_off);
                self.asm.cmp_rr(SCRATCH_GPR, rr);
            }
            (Location::Gpr(rl), Location::SpillGpr(r_off)) => {
                self.asm.load_spill_gpr(SCRATCH_GPR, r_off);
                self.asm.cmp_rr(rl, SCRATCH_GPR);
            }
            (Location::SpillGpr(l_off), Location::SpillGpr(r_off)) => {
                self.asm.load_spill_gpr(SCRATCH_GPR, l_off);
                self.asm.push(Gpr::Rax);
                self.asm.load_spill_gpr(Gpr::Rax, r_off + 8);
                self.asm.cmp_rr(SCRATCH_GPR, Gpr::Rax);
                self.asm.pop(Gpr::Rax);
            }
            _ => {
                return Err(format!(
                    "expected GPR operands for i64 cmp, got {:?} and {:?}",
                    loc_l, loc_r
                ));
            }
        }
        Ok(())
    }

    fn emit_select_i64(
        &mut self,
        dst: VReg,
        op: CmpOp,
        lhs: VReg,
        rhs: VReg,
        if_true: VReg,
        if_false: VReg,
    ) -> Result<(), String> {
        // Set EFLAGS via `cmp`. Subsequent `mov`, `push`, `pop`, and `cmovcc`
        // instructions all preserve EFLAGS.
        self.emit_cmp_i64(lhs, rhs)?;

        let cond = cmp_to_cond_i64(op);
        let (d, spill) = self.dst_gpr(dst)?;
        let loc_t = self.vreg_loc(if_true)?;
        let loc_f = self.vreg_loc(if_false)?;

        if let Location::Gpr(rt) = loc_t {
            if d == rt {
                // `d` already holds `if_true`; overwrite with `if_false` when `!cond`.
                let rf = self.load_gpr(if_false, SCRATCH_GPR)?;
                if rf != d {
                    self.asm.cmovcc_rr(invert_cond_i64(cond), d, rf);
                }
                return Ok(());
            }
        }

        if d == SCRATCH_GPR {
            // `dst` is spilled: compute into SCRATCH_GPR without clobbering flags.
            match loc_f {
                Location::Gpr(rf) => self.asm.mov_rr(SCRATCH_GPR, rf),
                Location::SpillGpr(f_off) => self.asm.load_spill_gpr(SCRATCH_GPR, f_off),
                other => return Err(format!("expected GPR for select if_false, got {:?}", other)),
            }
            match loc_t {
                Location::Gpr(rt) => self.asm.cmovcc_rr(cond, SCRATCH_GPR, rt),
                Location::SpillGpr(t_off) => {
                    self.asm.push(Gpr::Rax);
                    self.asm.load_spill_gpr(Gpr::Rax, t_off + 8);
                    self.asm.cmovcc_rr(cond, SCRATCH_GPR, Gpr::Rax);
                    self.asm.pop(Gpr::Rax);
                }
                other => return Err(format!("expected GPR for select if_true, got {:?}", other)),
            }
        } else {
            let rf = self.load_gpr(if_false, d)?;
            if d != rf {
                self.asm.mov_rr(d, rf);
            }
            let rt = self.load_gpr(if_true, SCRATCH_GPR)?;
            self.asm.cmovcc_rr(cond, d, rt);
        }

        if let Some(off) = spill {
            self.asm.store_spill_gpr(off, d);
        }
        Ok(())
    }

    fn emit_select_f32(
        &mut self,
        dst: VReg,
        op: CmpOp,
        lhs: VReg,
        rhs: VReg,
        if_true: VReg,
        if_false: VReg,
    ) -> Result<(), String> {
        let rl = self.load_ymm(lhs, SCRATCH_YMM_0)?;
        let rr = self.load_ymm(rhs, SCRATCH_YMM_1)?;
        self.asm.vcmpss(SCRATCH_YMM_0, rl, rr, cmp_to_vcmp(op));

        let loc_f = self.vreg_loc(if_false)?;
        let loc_t = self.vreg_loc(if_true)?;
        match self.vreg_loc(dst)? {
            Location::Ymm(d) => match (loc_f, loc_t) {
                (Location::SpillYmm(f_off), Location::SpillYmm(t_off)) => {
                    self.asm.load_spill_ymm(d, f_off);
                    self.asm.load_spill_ymm(SCRATCH_YMM_1, t_off);
                    self.asm.vblendvps_xmm(d, d, SCRATCH_YMM_1, SCRATCH_YMM_0);
                }
                _ => {
                    let rf = self.load_ymm(if_false, SCRATCH_YMM_1)?;
                    let rt = self.load_ymm(if_true, SCRATCH_YMM_1)?;
                    self.asm.vblendvps_xmm(d, rf, rt, SCRATCH_YMM_0);
                }
            },
            Location::SpillYmm(dst_off) => {
                if matches!(loc_f, Location::SpillYmm(_)) && matches!(loc_t, Location::SpillYmm(_))
                {
                    self.asm.sub_ri32(Gpr::Rsp, 32);
                    self.asm.store_spill_ymm(0, Ymm::Ymm0);
                    if let Location::SpillYmm(f_off) = loc_f {
                        self.asm.load_spill_ymm(Ymm::Ymm0, f_off + 32);
                    }
                    if let Location::SpillYmm(t_off) = loc_t {
                        self.asm.load_spill_ymm(SCRATCH_YMM_1, t_off + 32);
                    }
                    self.asm
                        .vblendvps_xmm(Ymm::Ymm0, Ymm::Ymm0, SCRATCH_YMM_1, SCRATCH_YMM_0);
                    self.asm.store_spill_ymm(dst_off + 32, Ymm::Ymm0);
                    self.asm.load_spill_ymm(Ymm::Ymm0, 0);
                    self.asm.add_ri32(Gpr::Rsp, 32);
                } else {
                    let rf = self.load_ymm(if_false, SCRATCH_YMM_1)?;
                    let rt = self.load_ymm(if_true, SCRATCH_YMM_1)?;
                    self.asm
                        .vblendvps_xmm(SCRATCH_YMM_1, rf, rt, SCRATCH_YMM_0);
                    self.asm.store_spill_ymm(dst_off, SCRATCH_YMM_1);
                }
            }
            other => return Err(format!("expected YMM location for SelectF32 dst, got {:?}", other)),
        }
        Ok(())
    }

    fn emit_vselect8(
        &mut self,
        dst: VReg,
        mask: VReg,
        if_true: VReg,
        if_false: VReg,
    ) -> Result<(), String> {
        let loc_m = self.vreg_loc(mask)?;
        let loc_t = self.vreg_loc(if_true)?;
        let loc_f = self.vreg_loc(if_false)?;
        let spill_count = [loc_m, loc_t, loc_f]
            .iter()
            .filter(|l| matches!(l, Location::SpillYmm(_)))
            .count();

        let (d, dst_spill) = self.dst_ymm(dst)?;
        if spill_count <= 2 {
            let mut next_scratch = 0usize;
            let mut load = |this: &mut Self, v: VReg| -> Result<Ymm, String> {
                match this.vreg_loc(v)? {
                    Location::Ymm(r) => Ok(r),
                    Location::SpillYmm(off) => {
                        let s = if next_scratch == 0 {
                            SCRATCH_YMM_0
                        } else {
                            SCRATCH_YMM_1
                        };
                        next_scratch += 1;
                        this.asm.load_spill_ymm(s, off);
                        Ok(s)
                    }
                    other => Err(format!("expected YMM location for {}, got {:?}", v, other)),
                }
            };
            let rm = load(self, mask)?;
            let rt = load(self, if_true)?;
            let rf = load(self, if_false)?;
            self.asm.vblendvps_ymm(d, rf, rt, rm);
            if let Some(off) = dst_spill {
                self.asm.store_spill_ymm(off, d);
            }
        } else {
            // All 3 inputs are spilled: borrow Ymm0 via the stack.
            self.asm.sub_ri32(Gpr::Rsp, 32);
            self.asm.store_spill_ymm(0, Ymm::Ymm0);
            if let Location::SpillYmm(m_off) = loc_m {
                self.asm.load_spill_ymm(SCRATCH_YMM_0, m_off + 32);
            }
            if let Location::SpillYmm(t_off) = loc_t {
                self.asm.load_spill_ymm(SCRATCH_YMM_1, t_off + 32);
            }
            if let Location::SpillYmm(f_off) = loc_f {
                self.asm.load_spill_ymm(Ymm::Ymm0, f_off + 32);
            }
            self.asm
                .vblendvps_ymm(SCRATCH_YMM_0, Ymm::Ymm0, SCRATCH_YMM_1, SCRATCH_YMM_0);
            self.asm.load_spill_ymm(Ymm::Ymm0, 0);
            self.asm.add_ri32(Gpr::Rsp, 32);
            self.store_ymm(dst, SCRATCH_YMM_0, true)?;
        }
        Ok(())
    }

    // -------------------------------------------------------------------------
    // Terminator Lowering
    // -------------------------------------------------------------------------

    fn emit_terminator(
        &mut self,
        term: &Terminator,
        next_block: Option<BlockId>,
    ) -> Result<(), String> {
        match *term {
            Terminator::Jump(target) => {
                if next_block != Some(target) {
                    let lbl = self.block_label(target)?;
                    self.asm.jmp(lbl);
                }
            }

            Terminator::BranchI64 {
                op,
                lhs,
                rhs,
                taken,
                not_taken,
                ..
            } => {
                self.emit_cmp_i64(lhs, rhs)?;
                let cond = cmp_to_cond_i64(op);
                if next_block == Some(not_taken) {
                    let taken_lbl = self.block_label(taken)?;
                    self.asm.jcc(cond, taken_lbl);
                } else if next_block == Some(taken) {
                    let not_taken_lbl = self.block_label(not_taken)?;
                    self.asm.jcc(invert_cond_i64(cond), not_taken_lbl);
                } else {
                    let taken_lbl = self.block_label(taken)?;
                    let not_taken_lbl = self.block_label(not_taken)?;
                    self.asm.jcc(cond, taken_lbl);
                    self.asm.jmp(not_taken_lbl);
                }
            }

            Terminator::BranchF32 {
                op,
                lhs,
                rhs,
                taken,
                not_taken,
                ..
            } => {
                let rl = self.load_ymm(lhs, SCRATCH_YMM_0)?;
                let rr = self.load_ymm(rhs, SCRATCH_YMM_1)?;
                self.asm.vucomiss(rl, rr);
                let taken_lbl = self.block_label(taken)?;
                self.asm.jcc(cmp_to_cond_f32(op), taken_lbl);
                if next_block != Some(not_taken) {
                    let not_taken_lbl = self.block_label(not_taken)?;
                    self.asm.jmp(not_taken_lbl);
                }
            }

            Terminator::Return(val) => {
                self.emit_epilogue(val)?;
            }
        }
        Ok(())
    }

    fn block_label(&self, id: BlockId) -> Result<Label, String> {
        self.block_labels
            .get(&id)
            .copied()
            .ok_or_else(|| format!("unknown target block {:?}", id))
    }
}

fn kernel_uses_ymm(kernel: &Kernel, regalloc: &RegAllocResult) -> bool {
    if regalloc.vec_spills > 0 {
        return true;
    }
    if kernel
        .vreg_types
        .iter()
        .any(|t| matches!(t, Type::Vec8F | Type::Vec8I32 | Type::Mask8))
    {
        return true;
    }
    for bb in &kernel.blocks {
        for inst in &bb.insts {
            if matches!(
                inst,
                Inst::Splat8 { .. }
                    | Inst::Zero8 { .. }
                    | Inst::Load8 { .. }
                    | Inst::Load8F16ToF32 { .. }
                    | Inst::Store8 { .. }
                    | Inst::Store8Stream { .. }
                    | Inst::VAdd8 { .. }
                    | Inst::VSub8 { .. }
                    | Inst::VMul8 { .. }
                    | Inst::VFma8 { .. }
                    | Inst::VMax8 { .. }
                    | Inst::VMin8 { .. }
                    | Inst::VSqrt8 { .. }
                    | Inst::VRsqrt8 { .. }
                    | Inst::VPerm8 { .. }
                    | Inst::VCmp8 { .. }
                    | Inst::VSelect8 { .. }
                    | Inst::VReduceAdd8 { .. }
                    | Inst::Zero8I32 { .. }
                    | Inst::Splat8I32 { .. }
                    | Inst::Load8I32 { .. }
                    | Inst::Load8U8ToI32 { .. }
                    | Inst::Store8I32 { .. }
                    | Inst::VAdd8I32 { .. }
                    | Inst::VSub8I32 { .. }
                    | Inst::VMul8I32 { .. }
                    | Inst::VMax8I32 { .. }
                    | Inst::VMin8I32 { .. }
                    | Inst::VCvtI32ToF32 { .. }
                    | Inst::VReduceAdd8I32 { .. }
            ) {
                return true;
            }
        }
    }
    false
}

fn pick_unused_gpr(avoid: &[Option<Gpr>]) -> Gpr {
    for &cand in &[Gpr::Rax, Gpr::Rcx, Gpr::Rdx] {
        if !avoid.iter().any(|&a| a == Some(cand)) {
            return cand;
        }
    }
    unreachable!("at most two GPRs are avoided")
}

fn cmp_to_cond_i64(op: CmpOp) -> Cond {
    match op {
        CmpOp::Eq => Cond::E,
        CmpOp::Ne => Cond::Ne,
        CmpOp::Lt => Cond::L,
        CmpOp::Le => Cond::Le,
        CmpOp::Gt => Cond::G,
        CmpOp::Ge => Cond::Ge,
    }
}

fn invert_cond_i64(c: Cond) -> Cond {
    match c {
        Cond::E => Cond::Ne,
        Cond::Ne => Cond::E,
        Cond::L => Cond::Ge,
        Cond::Ge => Cond::L,
        Cond::Le => Cond::G,
        Cond::G => Cond::Le,
        Cond::A => Cond::Be,
        Cond::Be => Cond::A,
        Cond::Ae => Cond::B,
        Cond::B => Cond::Ae,
    }
}

fn cmp_to_cond_f32(op: CmpOp) -> Cond {
    match op {
        CmpOp::Eq => Cond::E,
        CmpOp::Ne => Cond::Ne,
        CmpOp::Lt => Cond::B,
        CmpOp::Le => Cond::Be,
        CmpOp::Gt => Cond::A,
        CmpOp::Ge => Cond::Ae,
    }
}

fn cmp_to_vcmp(op: CmpOp) -> u8 {
    match op {
        CmpOp::Eq => vcmp::EQ,
        CmpOp::Ne => vcmp::NEQ,
        CmpOp::Lt => vcmp::LT,
        CmpOp::Le => vcmp::LE,
        CmpOp::Gt => vcmp::GT,
        CmpOp::Ge => vcmp::GE,
    }
}

// =============================================================================
// In-Memory JIT (Linux x86-64 mmap / mprotect / munmap)
// =============================================================================

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const PROT_EXEC: i32 = 4;
const MAP_PRIVATE: i32 = 2;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

/// Executable in-memory mapping holding a JIT-compiled Silica kernel.
pub struct JitKernel {
    ptr: *mut u8,
    len: usize,
}

impl JitKernel {
    /// Allocate an executable page-aligned buffer, copy `c.machine_code`, and
    /// flip protections to `PROT_READ | PROT_EXEC` (W^X).
    pub fn from_compiled(c: &CompiledKernel) -> Result<Self, String> {
        if c.machine_code.is_empty() {
            return Err(format!("kernel '{}' produced empty machine code", c.name));
        }

        let page_size = 4096usize;
        let len = (c.machine_code.len() + page_size - 1) & !(page_size - 1);

        let raw = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == MAP_FAILED || raw.is_null() {
            return Err("mmap failed while allocating JIT buffer".into());
        }

        unsafe {
            std::ptr::copy_nonoverlapping(
                c.machine_code.as_ptr(),
                raw as *mut u8,
                c.machine_code.len(),
            );
            if mprotect(raw, len, PROT_READ | PROT_EXEC) != 0 {
                munmap(raw, len);
                return Err("mprotect(PROT_READ | PROT_EXEC) failed for JIT buffer".into());
            }
        }

        Ok(Self {
            ptr: raw as *mut u8,
            len,
        })
    }

    /// Raw entry-point pointer suitable for transmuting to an `extern "C"` fn.
    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }
}

impl Drop for JitKernel {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut c_void, self.len);
            }
        }
    }
}

// =============================================================================
// ELF64 Relocatable Object (.o) Writer
// =============================================================================

/// Emit a standalone System V AMD64 `ET_REL` ELF64 object file containing
/// `.text`, `.note.GNU-stack`, `.strtab`, `.symtab`, and `.shstrtab`.
pub fn write_elf64_object(path: &Path, kernel: &CompiledKernel) -> Result<(), String> {
    let code = &kernel.machine_code;

    // .strtab: "\0<kernel.name>\0"
    let mut strtab = Vec::with_capacity(kernel.name.len() + 2);
    strtab.push(0);
    let sym_name_off = strtab.len() as u32;
    strtab.extend_from_slice(kernel.name.as_bytes());
    strtab.push(0);

    // .shstrtab: section names
    let mut shstrtab = Vec::new();
    shstrtab.push(0);
    let sh_name_text = push_cstr(&mut shstrtab, b".text");
    let sh_name_note = push_cstr(&mut shstrtab, b".note.GNU-stack");
    let sh_name_strtab = push_cstr(&mut shstrtab, b".strtab");
    let sh_name_symtab = push_cstr(&mut shstrtab, b".symtab");
    let sh_name_shstrtab = push_cstr(&mut shstrtab, b".shstrtab");

    // .symtab: [0] null symbol, [1] global STT_FUNC for kernel.name in .text (shndx=1)
    let mut symtab = Vec::with_capacity(48);
    symtab.extend_from_slice(&[0u8; 24]); // null symbol
    symtab.extend_from_slice(&sym_name_off.to_le_bytes()); // st_name
    symtab.push(0x12); // st_info: (STB_GLOBAL << 4) | STT_FUNC
    symtab.push(0); // st_other: STV_DEFAULT
    symtab.extend_from_slice(&1u16.to_le_bytes()); // st_shndx: .text
    symtab.extend_from_slice(&0u64.to_le_bytes()); // st_value
    symtab.extend_from_slice(&(code.len() as u64).to_le_bytes()); // st_size

    // Layout:
    //   [0..64)        Elf64_Ehdr
    //   [64..)         .text (32-byte aligned since 64 % 32 == 0)
    //   [note_off)     .note.GNU-stack (0 bytes)
    //   [strtab_off..) .strtab
    //   [symtab_off..) .symtab (8-byte aligned)
    //   [shstr_off..)  .shstrtab
    //   [shoff..)      6 x Elf64_Shdr (8-byte aligned)
    let mut buf = Vec::with_capacity(64 + code.len() + strtab.len() + symtab.len() + shstrtab.len() + 6 * 64 + 32);
    buf.resize(64, 0); // reserve ELF64 header

    let text_off = buf.len() as u64; // 64 (32-byte aligned)
    buf.extend_from_slice(code);

    let note_off = buf.len() as u64;

    let strtab_off = buf.len() as u64;
    buf.extend_from_slice(&strtab);

    pad_to(&mut buf, 8);
    let symtab_off = buf.len() as u64;
    buf.extend_from_slice(&symtab);

    let shstrtab_off = buf.len() as u64;
    buf.extend_from_slice(&shstrtab);

    pad_to(&mut buf, 8);
    let shoff = buf.len() as u64;

    // Fill Elf64_Ehdr at [0..64)
    let mut ehdr = [0u8; 64];
    ehdr[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    ehdr[4] = 2; // ELFCLASS64
    ehdr[5] = 1; // ELFDATA2LSB
    ehdr[6] = 1; // EV_CURRENT
    ehdr[7] = 0; // ELFOSABI_NONE (System V)
    ehdr[16..18].copy_from_slice(&1u16.to_le_bytes()); // e_type = ET_REL
    ehdr[18..20].copy_from_slice(&62u16.to_le_bytes()); // e_machine = EM_X86_64
    ehdr[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version = EV_CURRENT
    ehdr[40..48].copy_from_slice(&shoff.to_le_bytes()); // e_shoff
    ehdr[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    ehdr[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    ehdr[60..62].copy_from_slice(&6u16.to_le_bytes()); // e_shnum
    ehdr[62..64].copy_from_slice(&5u16.to_le_bytes()); // e_shstrndx
    buf[0..64].copy_from_slice(&ehdr);

    // [0] Null section header
    push_shdr(&mut buf, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    // [1] .text (SHT_PROGBITS=1, SHF_ALLOC|SHF_EXECINSTR=6, align=32)
    push_shdr(
        &mut buf,
        sh_name_text,
        1,
        0x6,
        text_off,
        code.len() as u64,
        0,
        0,
        32,
        0,
    );
    // [2] .note.GNU-stack (SHT_PROGBITS=1, flags=0, size=0, align=1)
    push_shdr(&mut buf, sh_name_note, 1, 0, note_off, 0, 0, 0, 1, 0);
    // [3] .strtab (SHT_STRTAB=3)
    push_shdr(
        &mut buf,
        sh_name_strtab,
        3,
        0,
        strtab_off,
        strtab.len() as u64,
        0,
        0,
        1,
        0,
    );
    // [4] .symtab (SHT_SYMTAB=2, sh_link=3, sh_info=1, align=8, entsize=24)
    push_shdr(
        &mut buf,
        sh_name_symtab,
        2,
        0,
        symtab_off,
        symtab.len() as u64,
        3,
        1,
        8,
        24,
    );
    // [5] .shstrtab (SHT_STRTAB=3)
    push_shdr(
        &mut buf,
        sh_name_shstrtab,
        3,
        0,
        shstrtab_off,
        shstrtab.len() as u64,
        0,
        0,
        1,
        0,
    );

    std::fs::write(path, &buf)
        .map_err(|e| format!("failed to write ELF64 object '{}': {}", path.display(), e))
}

fn push_cstr(table: &mut Vec<u8>, s: &[u8]) -> u32 {
    let off = table.len() as u32;
    table.extend_from_slice(s);
    table.push(0);
    off
}

fn pad_to(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

#[allow(clippy::too_many_arguments)]
fn push_shdr(
    buf: &mut Vec<u8>,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
) {
    buf.extend_from_slice(&sh_name.to_le_bytes());
    buf.extend_from_slice(&sh_type.to_le_bytes());
    buf.extend_from_slice(&sh_flags.to_le_bytes());
    buf.extend_from_slice(&0u64.to_le_bytes()); // sh_addr
    buf.extend_from_slice(&sh_offset.to_le_bytes());
    buf.extend_from_slice(&sh_size.to_le_bytes());
    buf.extend_from_slice(&sh_link.to_le_bytes());
    buf.extend_from_slice(&sh_info.to_le_bytes());
    buf.extend_from_slice(&sh_addralign.to_le_bytes());
    buf.extend_from_slice(&sh_entsize.to_le_bytes());
}

// =============================================================================
// C and Rust FFI Header Generators
// =============================================================================

/// Emit a C99/C++ compatible header declaring the System V AMD64 prototype
/// for `kernel`, preserving `const` (`ReadOnly`) and `restrict` (non-empty
/// `disjoint_from`) pointer qualifiers.
pub fn emit_c_header(kernel: &crate::ir::Kernel) -> String {
    let ret_ty = c_ret_type(kernel.ret_ty);
    let params = if kernel.params.is_empty() {
        "void".to_string()
    } else {
        kernel
            .params
            .iter()
            .map(format_c_param)
            .collect::<Vec<_>>()
            .join(", ")
    };

    format!(
        "#pragma once\n#include <stdint.h>\n\n#ifdef __cplusplus\nextern \"C\" {{\n#endif\n\n{ret_ty} {name}({params});\n\n#ifdef __cplusplus\n}}\n#endif\n",
        name = kernel.name
    )
}

fn c_ret_type(ty: Type) -> &'static str {
    match ty {
        Type::I64 => "int64_t",
        Type::U64 => "uint64_t",
        Type::F32 => "float",
        Type::Void => "void",
        Type::PtrF32 => "float *",
        Type::PtrI64 => "int64_t *",
        Type::PtrI32 => "int32_t *",
        Type::PtrU8 => "uint8_t *",
        Type::PtrF16 => "uint16_t *",
        Type::Vec8F | Type::Mask8 => "__m256",
        Type::Vec8I32 => "__m256i",
    }
}

fn format_c_param(param: &crate::ir::Param) -> String {
    let ptr_elem = match param.ty {
        Type::PtrF32 => Some("float"),
        Type::PtrI64 => Some("int64_t"),
        Type::PtrI32 => Some("int32_t"),
        Type::PtrU8 => Some("uint8_t"),
        Type::PtrF16 => Some("uint16_t"),
        _ => None,
    };

    if let Some(elem) = ptr_elem {
        let const_kw = if param.access == Some(RegionAccess::ReadOnly) {
            "const "
        } else {
            ""
        };
        let restrict_kw = if !param.disjoint_from.is_empty() {
            "restrict "
        } else {
            ""
        };
        format!("{const_kw}{elem} *{restrict_kw}{}", param.name)
    } else {
        format!("{} {}", c_ret_type(param.ty), param.name)
    }
}

/// Emit a Rust `extern "C"` FFI declaration for `kernel`, mapping `ReadOnly`
/// pointers to `*const T` and all other pointers to `*mut T`.
pub fn emit_rust_ffi(kernel: &crate::ir::Kernel) -> String {
    let params = kernel
        .params
        .iter()
        .map(format_rust_param)
        .collect::<Vec<_>>()
        .join(", ");

    let ret_suffix = match kernel.ret_ty {
        Type::Void => String::new(),
        other => format!(" -> {}", rust_type(other, false)),
    };

    format!(
        "extern \"C\" {{\n    pub fn {name}({params}){ret_suffix};\n}}\n",
        name = kernel.name
    )
}

fn rust_type(ty: Type, read_only: bool) -> &'static str {
    match ty {
        Type::I64 => "i64",
        Type::U64 => "u64",
        Type::F32 => "f32",
        Type::Void => "()",
        Type::PtrF32 => {
            if read_only { "*const f32" } else { "*mut f32" }
        }
        Type::PtrI64 => {
            if read_only { "*const i64" } else { "*mut i64" }
        }
        Type::PtrI32 => {
            if read_only { "*const i32" } else { "*mut i32" }
        }
        Type::PtrU8 => {
            if read_only { "*const u8" } else { "*mut u8" }
        }
        Type::PtrF16 => {
            if read_only { "*const u16" } else { "*mut u16" }
        }
        Type::Vec8F | Type::Mask8 => "core::arch::x86_64::__m256",
        Type::Vec8I32 => "core::arch::x86_64::__m256i",
    }
}

fn format_rust_param(param: &crate::ir::Param) -> String {
    let read_only = param.access == Some(RegionAccess::ReadOnly);
    format!("{}: {}", param.name, rust_type(param.ty, read_only))
}

// =============================================================================
// Unit Tests (JIT execution + ELF64 verification)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, Param, RegBudget};

    fn make_param(name: &str, ty: Type, vreg: u32) -> Param {
        Param {
            name: name.into(),
            ty,
            vreg: VReg(vreg),
            access: None,
            align: None,
            disjoint_from: vec![],
        }
    }

    #[test]
    fn jit_add_i64() {
        let kernel = Kernel {
            name: "add_i64".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![
                make_param("a", Type::I64, 0),
                make_param("b", Type::I64, 1),
            ],
            ret_ty: Type::I64,
            vreg_types: vec![Type::I64, Type::I64, Type::I64],
            blocks: vec![BasicBlock {
                id: BlockId(0),
                label: "entry".into(),
                align: None,
                is_loop_body: false,
                insts: vec![Inst::AddI64 {
                    dst: VReg(2),
                    a: VReg(0),
                    b: VReg(1),
                }],
                term: Terminator::Return(Some(VReg(2))),
            }],
            resolved_unrolls: Vec::new(),
        };

        let compiled = compile_kernel(&kernel).expect("compile add_i64");
        let jit = JitKernel::from_compiled(&compiled).expect("jit add_i64");
        let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(jit.as_ptr()) };

        assert_eq!(f(17, 25), 42);
        assert_eq!(f(-100, 37), -63);
        assert_eq!(f(0, 0), 0);
    }

    #[test]
    fn jit_select_i64() {
        // return (a > b) ? a : b  (branchless max)
        let kernel = Kernel {
            name: "max_i64".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![
                make_param("a", Type::I64, 0),
                make_param("b", Type::I64, 1),
            ],
            ret_ty: Type::I64,
            vreg_types: vec![Type::I64, Type::I64, Type::I64],
            blocks: vec![BasicBlock {
                id: BlockId(0),
                label: "entry".into(),
                align: None,
                is_loop_body: false,
                insts: vec![Inst::SelectI64 {
                    dst: VReg(2),
                    op: CmpOp::Gt,
                    lhs: VReg(0),
                    rhs: VReg(1),
                    if_true: VReg(0),
                    if_false: VReg(1),
                }],
                term: Terminator::Return(Some(VReg(2))),
            }],
            resolved_unrolls: Vec::new(),
        };

        let compiled = compile_kernel(&kernel).expect("compile max_i64");
        let jit = JitKernel::from_compiled(&compiled).expect("jit max_i64");
        let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(jit.as_ptr()) };

        assert_eq!(f(10, 3), 10);
        assert_eq!(f(-5, 9), 9);
        assert_eq!(f(7, 7), 7);
    }

    #[test]
    fn jit_vfma8_and_vreduce_add8() {
        // Compute dot product of 8 floats using Load8, Zero8, VFma8, VReduceAdd8.
        let kernel = Kernel {
            name: "dot8".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![
                make_param("a", Type::PtrF32, 0),
                make_param("b", Type::PtrF32, 1),
            ],
            ret_ty: Type::F32,
            vreg_types: vec![
                Type::PtrF32, // v0: a
                Type::PtrF32, // v1: b
                Type::Vec8F,  // v2: va
                Type::Vec8F,  // v3: vb
                Type::Vec8F,  // v4: acc
                Type::F32,    // v5: sum
            ],
            blocks: vec![BasicBlock {
                id: BlockId(0),
                label: "entry".into(),
                align: None,
                is_loop_body: false,
                insts: vec![
                    Inst::Zero8 { dst: VReg(4) },
                    Inst::Load8 {
                        dst: VReg(2),
                        base: VReg(0),
                        index: None,
                        scale: 1,
                        disp: 0,
                        aligned: false,
                    },
                    Inst::Load8 {
                        dst: VReg(3),
                        base: VReg(1),
                        index: None,
                        scale: 1,
                        disp: 0,
                        aligned: false,
                    },
                    Inst::VFma8 {
                        dst: VReg(4),
                        a: VReg(2),
                        b: VReg(3),
                        c: VReg(4),
                    },
                    Inst::VReduceAdd8 {
                        dst: VReg(5),
                        src: VReg(4),
                    },
                ],
                term: Terminator::Return(Some(VReg(5))),
            }],
            resolved_unrolls: Vec::new(),
        };

        let compiled = compile_kernel(&kernel).expect("compile dot8");
        let jit = JitKernel::from_compiled(&compiled).expect("jit dot8");
        let f: extern "C" fn(*const f32, *const f32) -> f32 =
            unsafe { std::mem::transmute(jit.as_ptr()) };

        let a: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b: [f32; 8] = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        // Expected: 2 + 6 + 12 + 20 + 30 + 42 + 56 + 72 = 240.0
        let result = f(a.as_ptr(), b.as_ptr());
        assert_eq!(result, 240.0);
    }

    #[test]
    fn elf64_object_header_and_sections() {
        let kernel = Kernel {
            name: "elf_add".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![
                make_param("a", Type::I64, 0),
                make_param("b", Type::I64, 1),
            ],
            ret_ty: Type::I64,
            vreg_types: vec![Type::I64, Type::I64, Type::I64],
            blocks: vec![BasicBlock {
                id: BlockId(0),
                label: "entry".into(),
                align: None,
                is_loop_body: false,
                insts: vec![Inst::AddI64 {
                    dst: VReg(2),
                    a: VReg(0),
                    b: VReg(1),
                }],
                term: Terminator::Return(Some(VReg(2))),
            }],
            resolved_unrolls: Vec::new(),
        };

        let compiled = compile_kernel(&kernel).expect("compile elf_add");
        let obj_path = std::env::temp_dir().join("silica_test_elf_add.o");
        write_elf64_object(&obj_path, &compiled).expect("write elf64");

        let bytes = std::fs::read(&obj_path).expect("read elf64");
        let _ = std::fs::remove_file(&obj_path);

        assert_eq!(&bytes[0..4], &[0x7F, b'E', b'L', b'F']);
        assert_eq!(bytes[4], 2); // ELFCLASS64
        assert_eq!(u16::from_le_bytes([bytes[16], bytes[17]]), 1); // ET_REL
        assert_eq!(u16::from_le_bytes([bytes[18], bytes[19]]), 62); // EM_X86_64
        assert_eq!(u16::from_le_bytes([bytes[60], bytes[61]]), 6); // 6 sections
        assert_eq!(u16::from_le_bytes([bytes[62], bytes[63]]), 5); // .shstrtab index
    }

    #[test]
    fn jit_bitwise_popcnt_tzcnt_and_imm() {
        let kernel = Kernel {
            name: "bitops".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![
                make_param("a", Type::I64, 0),
                make_param("b", Type::I64, 1),
            ],
            ret_ty: Type::I64,
            vreg_types: vec![Type::I64; 13],
            blocks: vec![BasicBlock {
                id: BlockId(0),
                label: "entry".into(),
                align: None,
                is_loop_body: false,
                insts: vec![
                    Inst::AndI64 { dst: VReg(2), a: VReg(0), b: VReg(1) },
                    Inst::OrI64 { dst: VReg(3), a: VReg(0), b: VReg(1) },
                    Inst::XorI64 { dst: VReg(4), a: VReg(3), b: VReg(2) },
                    Inst::AndImmI64 { dst: VReg(5), a: VReg(4), imm: 0xFF },
                    Inst::PopcntI64 { dst: VReg(6), a: VReg(5) },
                    Inst::TzcntI64 { dst: VReg(7), a: VReg(0) },
                    Inst::ShrI64 { dst: VReg(8), a: VReg(1), imm: 4 },
                    Inst::SarI64 { dst: VReg(9), a: VReg(0), imm: 2 },
                    Inst::AddI64 { dst: VReg(10), a: VReg(6), b: VReg(7) },
                    Inst::AddI64 { dst: VReg(11), a: VReg(10), b: VReg(8) },
                    Inst::AddI64 { dst: VReg(12), a: VReg(11), b: VReg(9) },
                ],
                term: Terminator::Return(Some(VReg(12))),
            }],
            resolved_unrolls: Vec::new(),
        };

        let compiled = compile_kernel(&kernel).expect("compile bitops");
        let jit = JitKernel::from_compiled(&compiled).expect("jit bitops");
        let f: extern "C" fn(i64, i64) -> i64 = unsafe { std::mem::transmute(jit.as_ptr()) };

        let expected = |a: i64, b: i64| -> i64 {
            let v2 = a & b;
            let v3 = a | b;
            let v4 = v3 ^ v2;
            let v5 = v4 & 0xFF;
            let v6 = v5.count_ones() as i64;
            let v7 = a.trailing_zeros() as i64;
            let v8 = ((b as u64) >> 4) as i64;
            let v9 = a >> 2;
            v6.wrapping_add(v7).wrapping_add(v8).wrapping_add(v9)
        };

        for &(a, b) in &[
            (0x40i64, 0xF5i64),
            (-16i64, -32i64),
            (0i64, 0x1234i64),
            (0x0F0F_0F00i64, 0x00FF_00AAi64),
        ] {
            assert_eq!(f(a, b), expected(a, b), "failed for a={a:#x}, b={b:#x}");
        }
    }

    #[test]
    fn jit_u8_widening_and_vec8i32_reduce() {
        // Compute sum_{i=0..8} (a[i] as i32 * scale - bias) -> i64 (sign-extended).
        let kernel = Kernel {
            name: "u8_widen_reduce".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![
                make_param("a", Type::PtrU8, 0),
                make_param("scale", Type::I64, 1),
                make_param("bias", Type::I64, 2),
            ],
            ret_ty: Type::I64,
            vreg_types: vec![
                Type::PtrU8,   // v0: a
                Type::I64,     // v1: scale
                Type::I64,     // v2: bias
                Type::Vec8I32, // v3: widened u8s
                Type::Vec8I32, // v4: splat scale
                Type::Vec8I32, // v5: splat bias
                Type::Vec8I32, // v6: prod
                Type::Vec8I32, // v7: prod - bias
                Type::Vec8I32, // v8: zero
                Type::Vec8I32, // v9: sum vec
                Type::I64,     // v10: reduced i64
            ],
            blocks: vec![BasicBlock {
                id: BlockId(0),
                label: "entry".into(),
                align: None,
                is_loop_body: false,
                insts: vec![
                    Inst::Load8U8ToI32 {
                        dst: VReg(3),
                        base: VReg(0),
                        index: None,
                        scale: 1,
                        disp: 0,
                    },
                    Inst::Splat8I32 { dst: VReg(4), scalar: VReg(1) },
                    Inst::Splat8I32 { dst: VReg(5), scalar: VReg(2) },
                    Inst::VMul8I32 { dst: VReg(6), a: VReg(3), b: VReg(4) },
                    Inst::VSub8I32 { dst: VReg(7), a: VReg(6), b: VReg(5) },
                    Inst::Zero8I32 { dst: VReg(8) },
                    Inst::VAdd8I32 { dst: VReg(9), a: VReg(7), b: VReg(8) },
                    Inst::VReduceAdd8I32 { dst: VReg(10), src: VReg(9) },
                ],
                term: Terminator::Return(Some(VReg(10))),
            }],
            resolved_unrolls: Vec::new(),
        };

        let compiled = compile_kernel(&kernel).expect("compile u8_widen_reduce");
        let jit = JitKernel::from_compiled(&compiled).expect("jit u8_widen_reduce");
        let f: extern "C" fn(*const u8, i64, i64) -> i64 =
            unsafe { std::mem::transmute(jit.as_ptr()) };

        let bytes: [u8; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        // Positive sum: (1+2+3+4+5+6+7+8)*10 - 8*5 = 360 - 40 = 320
        assert_eq!(f(bytes.as_ptr(), 10, 5), 320);
        // Negative sum: 36 - 80 = -44 (verifies 32->64 sign extension)
        assert_eq!(f(bytes.as_ptr(), 1, 10), -44);
    }

    #[test]
    fn jit_f16c_load8_and_load_scalar() {
        // Load 8 f16 values via Load8F16ToF32, horizontally sum them, then add
        // a 9th scalar f16 element via LoadF16 at disp=16.
        let kernel = Kernel {
            name: "f16_sum9".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![make_param("p", Type::PtrF16, 0)],
            ret_ty: Type::F32,
            vreg_types: vec![
                Type::PtrF16, // v0: p
                Type::Vec8F,  // v1: first 8 lanes widened to f32
                Type::F32,    // v2: sum of first 8
                Type::F32,    // v3: 9th scalar f16 widened to f32
                Type::F32,    // v4: total sum
            ],
            blocks: vec![BasicBlock {
                id: BlockId(0),
                label: "entry".into(),
                align: None,
                is_loop_body: false,
                insts: vec![
                    Inst::Load8F16ToF32 {
                        dst: VReg(1),
                        base: VReg(0),
                        index: None,
                        scale: 1,
                        disp: 0,
                    },
                    Inst::VReduceAdd8 { dst: VReg(2), src: VReg(1) },
                    Inst::LoadF16 {
                        dst: VReg(3),
                        base: VReg(0),
                        index: None,
                        scale: 1,
                        disp: 16,
                    },
                    Inst::AddF32 { dst: VReg(4), a: VReg(2), b: VReg(3) },
                ],
                term: Terminator::Return(Some(VReg(4))),
            }],
            resolved_unrolls: Vec::new(),
        };

        let compiled = compile_kernel(&kernel).expect("compile f16_sum9");
        let jit = JitKernel::from_compiled(&compiled).expect("jit f16_sum9");
        let f: extern "C" fn(*const u16) -> f32 =
            unsafe { std::mem::transmute(jit.as_ptr()) };

        // Exact IEEE-754 f16 encodings:
        // [1.0, 2.0, 0.5, -1.5, 3.0, 4.0, -2.0, 0.25, 1.5]
        let data: [u16; 9] = [
            0x3C00, 0x4000, 0x3800, 0xBE00, 0x4200, 0x4400, 0xC000, 0x3400, 0x3E00,
        ];
        assert_eq!(f(data.as_ptr()), 8.75);
    }

    #[test]
    fn emit_c_and_rust_ffi_headers() {
        let kernel = Kernel {
            name: "quant_dot".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![
                Param {
                    name: "a".into(),
                    ty: Type::PtrF32,
                    vreg: VReg(0),
                    access: Some(RegionAccess::ReadOnly),
                    align: Some(32),
                    disjoint_from: vec!["out".into()],
                },
                Param {
                    name: "b".into(),
                    ty: Type::PtrF16,
                    vreg: VReg(1),
                    access: Some(RegionAccess::ReadOnly),
                    align: None,
                    disjoint_from: vec!["out".into()],
                },
                Param {
                    name: "out".into(),
                    ty: Type::PtrI32,
                    vreg: VReg(2),
                    access: Some(RegionAccess::ReadWrite),
                    align: Some(32),
                    disjoint_from: vec!["a".into(), "b".into()],
                },
                Param {
                    name: "lut".into(),
                    ty: Type::PtrU8,
                    vreg: VReg(3),
                    access: Some(RegionAccess::ReadOnly),
                    align: None,
                    disjoint_from: vec![],
                },
                make_param("n", Type::I64, 4),
                make_param("flags", Type::U64, 5),
            ],
            ret_ty: Type::F32,
            vreg_types: vec![
                Type::PtrF32,
                Type::PtrF16,
                Type::PtrI32,
                Type::PtrU8,
                Type::I64,
                Type::U64,
            ],
            blocks: vec![],
            resolved_unrolls: Vec::new(),
        };

        let c_hdr = emit_c_header(&kernel);
        assert!(c_hdr.contains("#pragma once"));
        assert!(c_hdr.contains("#include <stdint.h>"));
        assert!(c_hdr.contains("#ifdef __cplusplus"));
        assert!(c_hdr.contains("extern \"C\" {"));
        assert!(c_hdr.contains(
            "float quant_dot(const float *restrict a, const uint16_t *restrict b, int32_t *restrict out, const uint8_t *lut, int64_t n, uint64_t flags);"
        ));

        let rs_ffi = emit_rust_ffi(&kernel);
        assert!(rs_ffi.contains("extern \"C\" {"));
        assert!(rs_ffi.contains(
            "pub fn quant_dot(a: *const f32, b: *const u16, out: *mut i32, lut: *const u8, n: i64, flags: u64) -> f32;"
        ));
    }
}
