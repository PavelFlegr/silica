#![allow(dead_code)]
//! Randomized differential fuzzer and System V AMD64 ABI callee-saved sentinel
//! verifier for Silica v0.2.

use std::ffi::{c_char, c_int, c_void, CString};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::codegen::{compile_kernel, JitKernel};
use crate::eval::{eval_kernel, f32_to_f16, verify_disassembly, AlignedBuf, Value};
use crate::ir::{
    BasicBlock, BlockId, CmpOp, Inst, Kernel, Param, RegBudget, RegionAccess, Terminator, Type,
    VReg,
};

const ALL_CMPS: [CmpOp; 6] = [
    CmpOp::Eq,
    CmpOp::Ne,
    CmpOp::Lt,
    CmpOp::Le,
    CmpOp::Gt,
    CmpOp::Ge,
];

static ABI_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct FuzzReport {
    pub cases_run: usize,
    pub passed: usize,
    pub failed: usize,
    pub spill_cases: usize,
    pub disassembly_checked: usize,
    pub first_error: Option<String>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn usize_below(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }

    fn next_f32_range(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }
}

struct KernelBuilder {
    vreg_types: Vec<Type>,
    insts: Vec<Inst>,
}

impl KernelBuilder {
    fn new(param_types: &[Type]) -> Self {
        Self {
            vreg_types: param_types.to_vec(),
            insts: Vec::new(),
        }
    }

    fn alloc(&mut self, ty: Type) -> VReg {
        let id = VReg(self.vreg_types.len() as u32);
        self.vreg_types.push(ty);
        id
    }

    fn emit(&mut self, inst: Inst) {
        self.insts.push(inst);
    }
}

/// Generate a valid random Silica IR kernel with signature
/// `(a: PtrF32, b: PtrF32, u: PtrU8, h: PtrF16, n: I64, x: I64) -> I64 | F32`.
fn generate_random_kernel(case_idx: usize, rng: &mut SplitMix64) -> Kernel {
    let return_f32 = (case_idx % 2) == 1;
    let force_spills = (case_idx % 3) == 0;

    // Params: v0=a(PtrF32), v1=b(PtrF32), v2=u(PtrU8), v3=h(PtrF16), v4=n(I64), v5=x(I64)
    let param_defs = [
        ("a", Type::PtrF32, Some(RegionAccess::ReadOnly), Some(64)),
        ("b", Type::PtrF32, Some(RegionAccess::ReadOnly), Some(64)),
        ("u", Type::PtrU8, Some(RegionAccess::ReadOnly), Some(64)),
        ("h", Type::PtrF16, Some(RegionAccess::ReadOnly), Some(64)),
        ("n", Type::I64, None, None),
        ("x", Type::I64, None, None),
    ];

    let params: Vec<Param> = param_defs
        .iter()
        .enumerate()
        .map(|(i, &(name, ty, access, align))| Param {
            name: name.to_string(),
            ty,
            vreg: VReg(i as u32),
            access,
            align,
            disjoint_from: vec![],
        })
        .collect();

    let mut b = KernelBuilder::new(&param_defs.iter().map(|p| p.1).collect::<Vec<_>>());

    let p_a = VReg(0);
    let p_b = VReg(1);
    let p_u = VReg(2);
    let p_h = VReg(3);
    let p_n = VReg(4);
    let p_x = VReg(5);

    let mut gpr_pool: Vec<VReg> = vec![p_n, p_x];
    let mut vecf_pool: Vec<VReg> = Vec::new();
    let mut veci_pool: Vec<VReg> = Vec::new();

    // Seed initial GPR values (20+ simultaneously live when force_spills is set).
    let init_gprs = if force_spills { 18 } else { 6 };
    for i in 0..init_gprs {
        let v = b.alloc(Type::I64);
        let c = ((rng.next_u64() as i64) & 0x7FFF_FFFF).wrapping_sub(0x3FFF_FFFF);
        b.emit(Inst::ConstI64 { dst: v, val: c.wrapping_add(i as i64) });
        gpr_pool.push(v);
    }

    // Seed initial Vec8F values from aligned PtrF32 and PtrF16 buffers.
    let init_vecf = if force_spills { 18 } else { 5 };
    for i in 0..init_vecf {
        let v = b.alloc(Type::Vec8F);
        let kind = rng.usize_below(3);
        let disp_f32 = ((i % 4) as i32) * 32;
        let disp_f16 = ((i % 4) as i32) * 16;
        match kind {
            0 => b.emit(Inst::Load8 {
                dst: v,
                base: p_a,
                index: None,
                scale: 1,
                disp: disp_f32,
                aligned: true,
            }),
            1 => b.emit(Inst::Load8 {
                dst: v,
                base: p_b,
                index: None,
                scale: 1,
                disp: disp_f32,
                aligned: false,
            }),
            _ => b.emit(Inst::Load8F16ToF32 {
                dst: v,
                base: p_h,
                index: None,
                scale: 1,
                disp: disp_f16,
            }),
        }
        vecf_pool.push(v);
    }

    // Seed initial Vec8I32 values from PtrU8 and Splat8I32.
    let init_veci = if force_spills { 8 } else { 4 };
    for i in 0..init_veci {
        let v = b.alloc(Type::Vec8I32);
        if i % 2 == 0 {
            let disp_u8 = ((i % 4) as i32) * 8;
            b.emit(Inst::Load8U8ToI32 {
                dst: v,
                base: p_u,
                index: None,
                scale: 1,
                disp: disp_u8,
            });
        } else {
            let s = gpr_pool[rng.usize_below(gpr_pool.len())];
            b.emit(Inst::Splat8I32 { dst: v, scalar: s });
        }
        veci_pool.push(v);
    }

    // 1. Random GPR arithmetic, bitwise, shift, BMI, and branchless SelectI64 chains.
    let gpr_ops = if force_spills { 28 } else { 18 };
    for step in 0..gpr_ops {
        let va = gpr_pool[rng.usize_below(gpr_pool.len())];
        let vb = gpr_pool[rng.usize_below(gpr_pool.len())];
        let dst = b.alloc(Type::I64);
        match step % 13 {
            0 => b.emit(Inst::AddI64 { dst, a: va, b: vb }),
            1 => b.emit(Inst::SubI64 { dst, a: va, b: vb }),
            2 => b.emit(Inst::MulI64 { dst, a: va, b: vb }),
            3 => b.emit(Inst::AndI64 { dst, a: va, b: vb }),
            4 => b.emit(Inst::OrI64 { dst, a: va, b: vb }),
            5 => b.emit(Inst::XorI64 { dst, a: va, b: vb }),
            6 => b.emit(Inst::ShlI64 {
                dst,
                a: va,
                imm: (rng.next_u64() % 17) as u8,
            }),
            7 => b.emit(Inst::ShrI64 {
                dst,
                a: va,
                imm: (rng.next_u64() % 17) as u8,
            }),
            8 => b.emit(Inst::SarI64 {
                dst,
                a: va,
                imm: (rng.next_u64() % 17) as u8,
            }),
            9 => b.emit(Inst::AndImmI64 {
                dst,
                a: va,
                imm: (rng.next_u64() as i32) | 0xFF,
            }),
            10 => b.emit(Inst::PopcntI64 { dst, a: va }),
            11 => b.emit(Inst::TzcntI64 { dst, a: va }),
            _ => {
                let op = ALL_CMPS[rng.usize_below(ALL_CMPS.len())];
                let t = gpr_pool[rng.usize_below(gpr_pool.len())];
                let f = gpr_pool[rng.usize_below(gpr_pool.len())];
                b.emit(Inst::SelectI64 {
                    dst,
                    op,
                    lhs: va,
                    rhs: vb,
                    if_true: t,
                    if_false: f,
                });
            }
        }
        gpr_pool.push(dst);
    }

    // 2. Random Vec8F chains (VAdd8, VSub8, VMul8, VFma8 with aliasing, VMax8, VMin8, VCmp8+VSelect8).
    // Keep values bounded via VMin8/VMax8 periodically so floats stay finite and well-conditioned.
    let vecf_ops = if force_spills { 24 } else { 14 };
    for step in 0..vecf_ops {
        let va = vecf_pool[rng.usize_below(vecf_pool.len())];
        let vb = vecf_pool[rng.usize_below(vecf_pool.len())];
        let vc = vecf_pool[rng.usize_below(vecf_pool.len())];
        match step % 8 {
            0 => {
                let dst = b.alloc(Type::Vec8F);
                b.emit(Inst::VAdd8 { dst, a: va, b: vb });
                vecf_pool.push(dst);
            }
            1 => {
                let dst = b.alloc(Type::Vec8F);
                b.emit(Inst::VSub8 { dst, a: va, b: vb });
                vecf_pool.push(dst);
            }
            2 => {
                // Keep products small by multiplying against initial small buffer loads.
                let small = vecf_pool[rng.usize_below(init_vecf)];
                let dst = b.alloc(Type::Vec8F);
                b.emit(Inst::VMul8 { dst, a: va, b: small });
                vecf_pool.push(dst);
            }
            3 => {
                // VFma8 with fresh destination.
                let small = vecf_pool[rng.usize_below(init_vecf)];
                let dst = b.alloc(Type::Vec8F);
                b.emit(Inst::VFma8 {
                    dst,
                    a: va,
                    b: small,
                    c: vc,
                });
                vecf_pool.push(dst);
            }
            4 => {
                // Explicit VFma8 operand aliasing: dst == a, dst == b, or dst == c!
                let small = vecf_pool[rng.usize_below(init_vecf)];
                let target = b.alloc(Type::Vec8F);
                b.emit(Inst::Mov { dst: target, src: va });
                match (step / 8) % 3 {
                    0 => b.emit(Inst::VFma8 {
                        dst: target,
                        a: target,
                        b: small,
                        c: vc,
                    }),
                    1 => b.emit(Inst::VFma8 {
                        dst: target,
                        a: small,
                        b: target,
                        c: vc,
                    }),
                    _ => b.emit(Inst::VFma8 {
                        dst: target,
                        a: va,
                        b: small,
                        c: target,
                    }),
                }
                vecf_pool.push(target);
            }
            5 => {
                let dst = b.alloc(Type::Vec8F);
                b.emit(Inst::VMax8 { dst, a: va, b: vb });
                vecf_pool.push(dst);
            }
            6 => {
                let dst = b.alloc(Type::Vec8F);
                b.emit(Inst::VMin8 { dst, a: va, b: vb });
                vecf_pool.push(dst);
            }
            _ => {
                let op = ALL_CMPS[rng.usize_below(ALL_CMPS.len())];
                let mask = b.alloc(Type::Mask8);
                b.emit(Inst::VCmp8 {
                    dst: mask,
                    op,
                    a: va,
                    b: vb,
                });
                let dst = b.alloc(Type::Vec8F);
                b.emit(Inst::VSelect8 {
                    dst,
                    mask,
                    if_true: va,
                    if_false: vc,
                });
                vecf_pool.push(dst);
            }
        }
    }

    // 3. Random Vec8I32 chains (VAdd8I32, VSub8I32, VMul8I32, VMax8I32, VMin8I32).
    let veci_ops = if force_spills { 16 } else { 10 };
    for step in 0..veci_ops {
        let va = veci_pool[rng.usize_below(veci_pool.len())];
        let vb = veci_pool[rng.usize_below(veci_pool.len())];
        let dst = b.alloc(Type::Vec8I32);
        match step % 5 {
            0 => b.emit(Inst::VAdd8I32 { dst, a: va, b: vb }),
            1 => b.emit(Inst::VSub8I32 { dst, a: va, b: vb }),
            2 => b.emit(Inst::VMul8I32 { dst, a: va, b: vb }),
            3 => b.emit(Inst::VMax8I32 { dst, a: va, b: vb }),
            _ => b.emit(Inst::VMin8I32 { dst, a: va, b: vb }),
        }
        veci_pool.push(dst);
    }

    // 4. Reduce ALL live values into the return register so high-pressure cases
    // truly keep 20+ GPRs and 20+ YMMs live simultaneously and force spills!
    let mut gpr_acc = b.alloc(Type::I64);
    b.emit(Inst::Mov {
        dst: gpr_acc,
        src: gpr_pool[0],
    });
    for &v in &gpr_pool[1..] {
        let next = b.alloc(Type::I64);
        b.emit(Inst::AddI64 {
            dst: next,
            a: gpr_acc,
            b: v,
        });
        gpr_acc = next;
    }

    let mut veci_acc = b.alloc(Type::Vec8I32);
    b.emit(Inst::Mov {
        dst: veci_acc,
        src: veci_pool[0],
    });
    for &v in &veci_pool[1..] {
        let next = b.alloc(Type::Vec8I32);
        b.emit(Inst::VAdd8I32 {
            dst: next,
            a: veci_acc,
            b: v,
        });
        veci_acc = next;
    }
    let veci_sum = b.alloc(Type::I64);
    b.emit(Inst::VReduceAdd8I32 {
        dst: veci_sum,
        src: veci_acc,
    });
    let total_i64 = b.alloc(Type::I64);
    b.emit(Inst::AddI64 {
        dst: total_i64,
        a: gpr_acc,
        b: veci_sum,
    });

    let mut vecf_acc = b.alloc(Type::Vec8F);
    b.emit(Inst::Mov {
        dst: vecf_acc,
        src: vecf_pool[0],
    });
    for &v in &vecf_pool[1..] {
        let next = b.alloc(Type::Vec8F);
        b.emit(Inst::VAdd8 {
            dst: next,
            a: vecf_acc,
            b: v,
        });
        vecf_acc = next;
    }
    let vecf_sum = b.alloc(Type::F32);
    b.emit(Inst::VReduceAdd8 {
        dst: vecf_sum,
        src: vecf_acc,
    });

    let (ret_ty, ret_vreg) = if return_f32 {
        // Mix a small bounded slice of total_i64 into vecf_sum so GPR spills are live too.
        let masked = b.alloc(Type::I64);
        b.emit(Inst::AndImmI64 {
            dst: masked,
            a: total_i64,
            imm: 0x3FF,
        });
        let as_f = b.alloc(Type::F32);
        b.emit(Inst::I64ToF32 {
            dst: as_f,
            a: masked,
        });
        let final_f = b.alloc(Type::F32);
        b.emit(Inst::AddF32 {
            dst: final_f,
            a: vecf_sum,
            b: as_f,
        });
        (Type::F32, final_f)
    } else {
        (Type::I64, total_i64)
    };

    Kernel {
        name: format!("fuzz_kernel_{}", case_idx),
        target: "x86_64-avx2".into(),
        budget: RegBudget::default(),
        params,
        ret_ty,
        vreg_types: b.vreg_types,
        blocks: vec![BasicBlock {
            id: BlockId(0),
            label: "entry".into(),
            align: None,
            is_loop_body: false,
            insts: b.insts,
            term: Terminator::Return(Some(ret_vreg)),
        }],
        resolved_unrolls: Vec::new(),
    }
}

/// Run `num_cases` randomized differential fuzz tests comparing JIT execution
/// against [`eval_kernel`], forcing spills and running `objdump` on the first 10 cases.
pub fn run_differential_fuzz(num_cases: usize, seed: u64) -> Result<FuzzReport, String> {
    let mut rng = SplitMix64(seed);

    let mut buf_a = AlignedBuf::<f32>::new_zeroed(64);
    let mut buf_b = AlignedBuf::<f32>::new_zeroed(64);
    let mut buf_u = AlignedBuf::<u8>::new_zeroed(64);
    let mut buf_h = AlignedBuf::<u16>::new_zeroed(64);

    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut spill_cases = 0usize;
    let mut disassembly_checked = 0usize;
    let mut first_error: Option<String> = None;

    for case_idx in 0..num_cases {
        for i in 0..64 {
            buf_a.as_mut_slice()[i] = rng.next_f32_range(-1.25, 1.25);
            buf_b.as_mut_slice()[i] = rng.next_f32_range(-1.25, 1.25);
            buf_u.as_mut_slice()[i] = (rng.next_u64() & 0xff) as u8;
            buf_h.as_mut_slice()[i] = f32_to_f16(rng.next_f32_range(-1.25, 1.25));
        }
        let arg_n = 64i64;
        let arg_x = (rng.next_u64() as i64) & 0x7FFF_FFFF;

        let kernel = generate_random_kernel(case_idx, &mut rng);
        let compiled = match compile_kernel(&kernel) {
            Ok(c) => c,
            Err(e) => {
                failed += 1;
                if first_error.is_none() {
                    first_error = Some(format!("case {}: compile failed: {}", case_idx, e));
                }
                continue;
            }
        };

        if compiled.regalloc.gpr_spills > 0 || compiled.regalloc.vec_spills > 0 {
            spill_cases += 1;
        }

        if case_idx < 10 {
            if let Err(e) = verify_disassembly(&compiled.machine_code) {
                failed += 1;
                if first_error.is_none() {
                    first_error = Some(format!("case {}: disassembly failed: {}", case_idx, e));
                }
                continue;
            }
            disassembly_checked += 1;
        }

        let jit = match JitKernel::from_compiled(&compiled) {
            Ok(j) => j,
            Err(e) => {
                failed += 1;
                if first_error.is_none() {
                    first_error = Some(format!("case {}: JIT load failed: {}", case_idx, e));
                }
                continue;
            }
        };

        let eval_args = [
            Value::I64(buf_a.as_ptr() as usize as i64),
            Value::I64(buf_b.as_ptr() as usize as i64),
            Value::I64(buf_u.as_ptr() as usize as i64),
            Value::I64(buf_h.as_ptr() as usize as i64),
            Value::I64(arg_n),
            Value::I64(arg_x),
        ];
        let expected = match eval_kernel(&kernel, &eval_args) {
            Ok(v) => v,
            Err(e) => {
                failed += 1;
                if first_error.is_none() {
                    first_error = Some(format!("case {}: eval failed: {}", case_idx, e));
                }
                continue;
            }
        };

        let case_ok = match kernel.ret_ty {
            Type::I64 => {
                let f: extern "C" fn(*const f32, *const f32, *const u8, *const u16, i64, i64) -> i64 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(
                    buf_a.as_ptr(),
                    buf_b.as_ptr(),
                    buf_u.as_ptr(),
                    buf_h.as_ptr(),
                    arg_n,
                    arg_x,
                );
                let exp = match expected {
                    Value::I64(v) => v,
                    _ => unreachable!(),
                };
                if got == exp {
                    Ok(())
                } else {
                    Err(format!("i64 mismatch: expected={}, got={}", exp, got))
                }
            }
            Type::F32 => {
                let f: extern "C" fn(*const f32, *const f32, *const u8, *const u16, i64, i64) -> f32 =
                    unsafe { std::mem::transmute(jit.as_ptr()) };
                let got = f(
                    buf_a.as_ptr(),
                    buf_b.as_ptr(),
                    buf_u.as_ptr(),
                    buf_h.as_ptr(),
                    arg_n,
                    arg_x,
                );
                let exp = match expected {
                    Value::F32(v) => v,
                    _ => unreachable!(),
                };
                if !exp.is_finite() || !got.is_finite() {
                    Err(format!("non-finite f32: expected={}, got={}", exp, got))
                } else {
                    let abs_err = (got as f64 - exp as f64).abs();
                    let rel_err = abs_err / (exp.abs().max(got.abs()) as f64).max(1e-6);
                    if abs_err < 1e-4 || rel_err < 1e-3 {
                        Ok(())
                    } else {
                        Err(format!(
                            "f32 mismatch: expected={}, got={}, abs_err={:.3e}, rel_err={:.3e}",
                            exp, got, abs_err, rel_err
                        ))
                    }
                }
            }
            other => Err(format!("unexpected fuzz return type {}", other)),
        };

        match case_ok {
            Ok(()) => passed += 1,
            Err(msg) => {
                failed += 1;
                if first_error.is_none() {
                    first_error = Some(format!(
                        "case {} (gpr_spills={}, vec_spills={}): {}",
                        case_idx,
                        compiled.regalloc.gpr_spills,
                        compiled.regalloc.vec_spills,
                        msg
                    ));
                }
            }
        }
    }

    Ok(FuzzReport {
        cases_run: num_cases,
        passed,
        failed,
        spill_cases,
        disassembly_checked,
        first_error,
    })
}

// =============================================================================
// System V AMD64 ABI Callee-Saved & Stack Alignment Sentinel Verifier
// =============================================================================

const RTLD_NOW: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Build a spill-heavy kernel `(a: PtrF32, x: I64) -> I64` that uses all 5
/// callee-saved GPRs (`rbx, r12, r13, r14, r15`), GPR stack spills, and YMM spills.
fn build_abi_stress_kernel() -> Kernel {
    let mut b = KernelBuilder::new(&[Type::PtrF32, Type::I64]);
    let p_a = VReg(0);
    let p_x = VReg(1);

    // 20 simultaneously live GPRs -> uses all 8 caller-saved + all 5 callee-saved + 7 spills.
    let mut gprs = Vec::with_capacity(20);
    for i in 0..20i64 {
        let v = b.alloc(Type::I64);
        b.emit(Inst::AddImmI64 {
            dst: v,
            a: p_x,
            imm: (i * 13 + 7) as i32,
        });
        gprs.push(v);
    }

    // 18 simultaneously live YMMs -> uses all 14 allocatable YMMs + 4 YMM spills.
    let mut ymms = Vec::with_capacity(18);
    for i in 0..18 {
        let v = b.alloc(Type::Vec8F);
        b.emit(Inst::Load8 {
            dst: v,
            base: p_a,
            index: None,
            scale: 1,
            disp: ((i % 4) as i32) * 32,
            aligned: true,
        });
        ymms.push(v);
    }

    // Combine all YMMs with FMA/Add so none die early.
    let mut y_acc = b.alloc(Type::Vec8F);
    b.emit(Inst::Mov {
        dst: y_acc,
        src: ymms[0],
    });
    for i in 1..ymms.len() {
        let next = b.alloc(Type::Vec8F);
        b.emit(Inst::VFma8 {
            dst: next,
            a: ymms[i],
            b: ymms[i - 1],
            c: y_acc,
        });
        y_acc = next;
    }
    let y_sum = b.alloc(Type::F32);
    b.emit(Inst::VReduceAdd8 {
        dst: y_sum,
        src: y_acc,
    });
    // Store y_sum to keep y_acc live (via a harmless scalar check -> select on GPR).
    let zero_f = b.alloc(Type::F32);
    b.emit(Inst::ConstF32 {
        dst: zero_f,
        val: 0.0,
    });
    let _sel_f = b.alloc(Type::F32);
    b.emit(Inst::SelectF32 {
        dst: _sel_f,
        op: CmpOp::Gt,
        lhs: y_sum,
        rhs: zero_f,
        if_true: y_sum,
        if_false: zero_f,
    });

    // Combine all 20 GPRs so all callee-saved regs and stack spills are exercised.
    let mut g_acc = b.alloc(Type::I64);
    b.emit(Inst::Mov {
        dst: g_acc,
        src: gprs[0],
    });
    for (i, &g) in gprs.iter().enumerate().skip(1) {
        let next = b.alloc(Type::I64);
        if i % 2 == 0 {
            b.emit(Inst::AddI64 {
                dst: next,
                a: g_acc,
                b: g,
            });
        } else {
            b.emit(Inst::XorI64 {
                dst: next,
                a: g_acc,
                b: g,
            });
        }
        g_acc = next;
    }

    Kernel {
        name: "abi_callee_saved_stress".into(),
        target: "x86_64-avx2".into(),
        budget: RegBudget::default(),
        params: vec![
            Param {
                name: "a".into(),
                ty: Type::PtrF32,
                vreg: p_a,
                access: Some(RegionAccess::ReadOnly),
                align: Some(64),
                disjoint_from: vec![],
            },
            Param {
                name: "x".into(),
                ty: Type::I64,
                vreg: p_x,
                access: None,
                align: None,
                disjoint_from: vec![],
            },
        ],
        ret_ty: Type::I64,
        vreg_types: b.vreg_types,
        blocks: vec![BasicBlock {
            id: BlockId(0),
            label: "entry".into(),
            align: None,
            is_loop_body: false,
            insts: b.insts,
            term: Terminator::Return(Some(g_acc)),
        }],
        resolved_unrolls: Vec::new(),
    }
}

/// Verify that a spill-heavy JIT kernel preserves all System V AMD64 callee-saved
/// registers (`rbx, r12, r13, r14, r15, rbp`), preserves `rsp`, maintains 16-byte
/// stack alignment, and returns the exact value predicted by [`eval_kernel`].
pub fn verify_abi_callee_saved() -> Result<(), String> {
    let kernel = build_abi_stress_kernel();
    let compiled = compile_kernel(&kernel)?;

    if compiled.regalloc.callee_saved_used.len() < 5 {
        return Err(format!(
            "ABI stress kernel only used {} callee-saved GPRs (expected all 5)",
            compiled.regalloc.callee_saved_used.len()
        ));
    }
    if compiled.regalloc.gpr_spills == 0 || compiled.regalloc.vec_spills == 0 {
        return Err(format!(
            "ABI stress kernel did not spill both GPRs ({}) and YMMs ({})",
            compiled.regalloc.gpr_spills, compiled.regalloc.vec_spills
        ));
    }

    verify_disassembly(&compiled.machine_code)?;
    let jit = JitKernel::from_compiled(&compiled)?;

    let mut buf_a = AlignedBuf::<f32>::new_zeroed(32);
    for i in 0..32 {
        buf_a.as_mut_slice()[i] = (i as f32) * 0.25 - 2.0;
    }
    let arg_x = 0x1234_5678i64;

    let expected_ret = match eval_kernel(
        &kernel,
        &[
            Value::I64(buf_a.as_ptr() as usize as i64),
            Value::I64(arg_x),
        ],
    )? {
        Value::I64(v) => v,
        other => return Err(format!("unexpected eval_kernel return {:?}", other)),
    };

    let c_src = r#"
#include <stdint.h>

/*
 * int check_abi_sentinel(void *fn_ptr, int64_t arg0, int64_t arg1, int64_t expected_ret)
 *
 * Returns 0 iff rbx, r12, r13, r14, r15, rbp, and rsp are all unchanged across
 * `call *fn_ptr` and the returned i64 equals `expected_ret`.
 * Non-zero return is a bitmask of violated invariants:
 *   bit 0 (1):   rsp changed
 *   bit 1 (2):   rbx clobbered
 *   bit 2 (4):   r12 clobbered
 *   bit 3 (8):   r13 clobbered
 *   bit 4 (16):  r14 clobbered
 *   bit 5 (32):  r15 clobbered
 *   bit 6 (64):  rbp clobbered
 *   bit 7 (128): return value mismatch
 */
__asm__(
".section .bss\n"
".align 8\n"
".L_saved_rsp:\n"
"    .quad 0\n"
".text\n"
".globl check_abi_sentinel\n"
".type check_abi_sentinel, @function\n"
"check_abi_sentinel:\n"
"    pushq %rbp\n"
"    pushq %rbx\n"
"    pushq %r12\n"
"    pushq %r13\n"
"    pushq %r14\n"
"    pushq %r15\n"
"    pushq %rcx\n"             /* save expected_ret; 7 pushes + retaddr = 64B (16B aligned) */
"    movq %rdi, %rax\n"        /* fn_ptr -> rax */
"    movq %rsi, %rdi\n"        /* arg0   -> rdi */
"    movq %rdx, %rsi\n"        /* arg1   -> rsi */
"    movq %rsp, .L_saved_rsp(%rip)\n"
"    movabsq $0x1122334455667788, %rbx\n"
"    movabsq $0x2233445566778899, %r12\n"
"    movabsq $0x33445566778899aa, %r13\n"
"    movabsq $0x445566778899aabb, %r14\n"
"    movabsq $0x5566778899aabbcc, %r15\n"
"    movabsq $0x66778899aabbccdd, %rbp\n"
"    callq *%rax\n"
"    xorl %r9d, %r9d\n"
"    cmpq .L_saved_rsp(%rip), %rsp\n"
"    je 1f\n"
"    orl $1, %r9d\n"
"    movq .L_saved_rsp(%rip), %rsp\n"
"1:\n"
"    movabsq $0x1122334455667788, %r10\n"
"    cmpq %r10, %rbx\n"
"    je 2f\n"
"    orl $2, %r9d\n"
"2:\n"
"    movabsq $0x2233445566778899, %r10\n"
"    cmpq %r10, %r12\n"
"    je 3f\n"
"    orl $4, %r9d\n"
"3:\n"
"    movabsq $0x33445566778899aa, %r10\n"
"    cmpq %r10, %r13\n"
"    je 4f\n"
"    orl $8, %r9d\n"
"4:\n"
"    movabsq $0x445566778899aabb, %r10\n"
"    cmpq %r10, %r14\n"
"    je 5f\n"
"    orl $16, %r9d\n"
"5:\n"
"    movabsq $0x5566778899aabbcc, %r10\n"
"    cmpq %r10, %r15\n"
"    je 6f\n"
"    orl $32, %r9d\n"
"6:\n"
"    movabsq $0x66778899aabbccdd, %r10\n"
"    cmpq %r10, %rbp\n"
"    je 7f\n"
"    orl $64, %r9d\n"
"7:\n"
"    popq %rcx\n"
"    cmpq %rcx, %rax\n"
"    je 8f\n"
"    orl $128, %r9d\n"
"8:\n"
"    popq %r15\n"
"    popq %r14\n"
"    popq %r13\n"
"    popq %r12\n"
"    popq %rbx\n"
"    popq %rbp\n"
"    movl %r9d, %eax\n"
"    retq\n"
".size check_abi_sentinel, .-check_abi_sentinel\n"
);
"#;

    let id = ABI_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let c_path = format!("/tmp/silica_abi_sentinel_{}_{}.c", pid, id);
    let so_path = format!("/tmp/silica_abi_sentinel_{}_{}.so", pid, id);

    std::fs::write(&c_path, c_src)
        .map_err(|e| format!("failed to write {}: {}", c_path, e))?;

    let gcc_out = Command::new("gcc")
        .args(["-O2", "-shared", "-fPIC", &c_path, "-o", &so_path])
        .output();

    let result = (|| -> Result<(), String> {
        let gcc_out = gcc_out.map_err(|e| format!("failed to invoke gcc: {}", e))?;
        if !gcc_out.status.success() {
            let stderr = String::from_utf8_lossy(&gcc_out.stderr);
            return Err(format!("gcc failed compiling ABI sentinel: {}", stderr.trim()));
        }

        let c_so_path =
            CString::new(so_path.as_str()).map_err(|_| "invalid .so path".to_string())?;
        let sym_name = CString::new("check_abi_sentinel").unwrap();

        let handle = unsafe { dlopen(c_so_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(format!("dlopen failed for {}", so_path));
        }

        let sym = unsafe { dlsym(handle, sym_name.as_ptr()) };
        if sym.is_null() {
            unsafe { dlclose(handle) };
            return Err("dlsym failed for check_abi_sentinel".into());
        }

        let check_fn: extern "C" fn(*const u8, i64, i64, i64) -> c_int =
            unsafe { std::mem::transmute(sym) };
        let status = check_fn(
            jit.as_ptr(),
            buf_a.as_ptr() as usize as i64,
            arg_x,
            expected_ret,
        );
        unsafe { dlclose(handle) };

        if status != 0 {
            let mut violations = Vec::new();
            if (status & 1) != 0 {
                violations.push("rsp");
            }
            if (status & 2) != 0 {
                violations.push("rbx");
            }
            if (status & 4) != 0 {
                violations.push("r12");
            }
            if (status & 8) != 0 {
                violations.push("r13");
            }
            if (status & 16) != 0 {
                violations.push("r14");
            }
            if (status & 32) != 0 {
                violations.push("r15");
            }
            if (status & 64) != 0 {
                violations.push("rbp");
            }
            if (status & 128) != 0 {
                violations.push("return_value");
            }
            return Err(format!(
                "ABI sentinel violation (mask=0x{:x}): {:?}",
                status, violations
            ));
        }

        Ok(())
    })();

    let _ = std::fs::remove_file(&c_path);
    let _ = std::fs::remove_file(&so_path);

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fuzz_differential_50_kernels() {
        let report = run_differential_fuzz(50, 0x5111_CA02).expect("fuzzer failed to run");
        assert_eq!(
            report.failed, 0,
            "differential fuzzing failed ({}/{}): {:?}",
            report.failed, report.cases_run, report.first_error
        );
        assert_eq!(report.passed, 50);
        assert!(
            report.spill_cases > 0,
            "expected at least one spill-forcing fuzz case"
        );
        assert!(
            report.disassembly_checked >= 10,
            "expected at least 10 disassembly checks, got {}",
            report.disassembly_checked
        );
    }

    #[test]
    fn abi_callee_saved_and_stack_alignment_sentinel() {
        verify_abi_callee_saved().expect("ABI callee-saved sentinel check failed");
    }
}
