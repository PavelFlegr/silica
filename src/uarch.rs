//! Microarchitecture modeling (AMD Zen 3), Linux `perf_event_open` hardware
//! counter measurement, and structured JSON diagnostic reporting for Silica.
//!
//! Zero external crate dependencies: uses pure `std` plus raw Linux x86-64
//! syscalls for `perf_event_open`.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::fmt::Write as _;
use std::time::Instant;

use crate::ir::{BasicBlock, BlockId, Inst, Kernel, Terminator, VReg};

// ============================================================================
// 1. Zen 3 Static Microarchitecture Analyzer
// ============================================================================

/// Static microarchitectural analysis of a Silica kernel targeting AMD Zen 3.
#[derive(Debug, Clone)]
pub struct Zen3Analysis {
    pub hot_loop_uops: usize,
    pub alu_cycles: f64,
    pub load_cycles: f64,
    pub store_cycles: f64,
    pub fp_fma_cycles: f64,
    pub fp_add_cycles: f64,
    pub throughput_bound_cycles: f64,
    pub critical_path_cycles: f64,
    pub predicted_ipc: f64,
    pub bottleneck: String,
    pub loop_branches: usize,
    pub loop_branchless_selects: usize,
    pub loop_aligned_32: bool,
    pub recommendations: Vec<String>,
}

/// Resource usage and execution latency of a single IR instruction on Zen 3.
struct InstCost {
    uops: usize,
    alu_ops: usize,
    load_ops: usize,
    store_ops: usize,
    prefetch_ops: usize,
    fp_fma_ops: usize,
    fp_add_ops: usize,
    /// FP ops executable on any of the 4 FP pipes (FP0/FP1/FP2/FP3), e.g. `vblendvps`.
    fp_any_ops: usize,
    /// Non-pipelined FP divider/sqrt reciprocal throughput demand in cycles (e.g. `vsqrtps`).
    fp_div_cycles: f64,
    latency: f64,
    is_branchless_select: bool,
}

impl InstCost {
    const fn zero() -> Self {
        Self {
            uops: 0,
            alu_ops: 0,
            load_ops: 0,
            store_ops: 0,
            prefetch_ops: 0,
            fp_fma_ops: 0,
            fp_add_ops: 0,
            fp_any_ops: 0,
            fp_div_cycles: 0.0,
            latency: 0.0,
            is_branchless_select: false,
        }
    }
}

/// Maps a single Silica IR instruction to its Zen 3 port demand and latency.
fn zen3_inst_cost(inst: &Inst) -> InstCost {
    let mut c = InstCost::zero();
    match inst {
        // Constants & moves
        Inst::ConstI64 { .. } => {
            c.uops = 1;
            c.alu_ops = 1;
            c.latency = 1.0;
        }
        Inst::ConstF32 { .. } => {
            // Materialized from constant pool or immediate load.
            c.uops = 1;
            c.load_ops = 1;
            c.latency = 4.0;
        }
        Inst::Mov { .. } => {
            // Rename-stage move elimination on Zen 3: consumes 1 dispatch uop, 0 exec latency.
            c.uops = 1;
            c.latency = 0.0;
        }

        // Scalar integer ALU (4 ALU pipes/cycle)
        Inst::AddI64 { .. }
        | Inst::SubI64 { .. }
        | Inst::AndI64 { .. }
        | Inst::OrI64 { .. }
        | Inst::XorI64 { .. }
        | Inst::ShlI64 { .. }
        | Inst::ShrI64 { .. }
        | Inst::SarI64 { .. }
        | Inst::AddImmI64 { .. }
        | Inst::AndImmI64 { .. }
        | Inst::PopcntI64 { .. }
        | Inst::TzcntI64 { .. } => {
            c.uops = 1;
            c.alu_ops = 1;
            c.latency = 1.0;
        }
        Inst::MulI64 { .. } => {
            c.uops = 1;
            c.alu_ops = 1;
            c.latency = 3.0;
        }
        Inst::SelectI64 { .. } => {
            // Guaranteed branchless: `cmp` + `cmovcc` = 2 ALU uops.
            c.uops = 2;
            c.alu_ops = 2;
            c.latency = 2.0;
            c.is_branchless_select = true;
        }

        // Scalar & vector FP FMA / Mul (FP0, FP1: 2/cycle)
        Inst::VFma8 { .. } | Inst::FmaF32 { .. } => {
            c.uops = 1;
            c.fp_fma_ops = 1;
            c.latency = 4.0;
        }
        Inst::VMul8 { .. } | Inst::MulF32 { .. } => {
            c.uops = 1;
            c.fp_fma_ops = 1;
            c.latency = 3.0;
        }
        Inst::VSqrt8 { .. } => {
            // `vsqrtps ymm`: 1 FP uop on divider (FP1), 14-cycle latency, ~4-5 cyc reciprocal throughput.
            c.uops = 1;
            c.fp_fma_ops = 1;
            c.fp_div_cycles = 4.5;
            c.latency = 14.0;
        }
        Inst::VRsqrt8 { .. } => {
            // `vrsqrtps ymm`: 1 FP uop, 4-cycle latency.
            c.uops = 1;
            c.fp_fma_ops = 1;
            c.latency = 4.0;
        }

        // Scalar & vector FP Add / Sub / Cmp / Min / Max / Convert (FP2, FP3: 2/cycle)
        Inst::VAdd8 { .. }
        | Inst::VSub8 { .. }
        | Inst::VCmp8 { .. }
        | Inst::VMax8 { .. }
        | Inst::VMin8 { .. }
        | Inst::AddF32 { .. }
        | Inst::SubF32 { .. }
        | Inst::I64ToF32 { .. }
        | Inst::VCvtI32ToF32 { .. } => {
            c.uops = 1;
            c.fp_add_ops = 1;
            c.latency = 3.0;
        }
        Inst::VPerm8 { .. } => {
            // `vpermps ymm`: 1 FP shuffle uop, 3-cycle latency.
            c.uops = 1;
            c.fp_any_ops = 1;
            c.latency = 3.0;
        }
        Inst::VSelect8 { .. } => {
            // `vblendvps`: 1-cycle latency, executes on FP0/FP1/FP2/FP3.
            c.uops = 1;
            c.fp_any_ops = 1;
            c.latency = 1.0;
            c.is_branchless_select = true;
        }
        Inst::SelectF32 { .. } => {
            // `vcmpss` (FP2/3, 3 cyc) + `vblendvps` (FP0/1/2/3, 1 cyc).
            c.uops = 2;
            c.fp_add_ops = 1;
            c.fp_any_ops = 1;
            c.latency = 4.0;
            c.is_branchless_select = true;
        }

        // AVX2 256-bit integer vector ops
        Inst::Zero8I32 { .. }
        | Inst::Splat8I32 { .. }
        | Inst::VAdd8I32 { .. }
        | Inst::VSub8I32 { .. }
        | Inst::VMax8I32 { .. }
        | Inst::VMin8I32 { .. } => {
            c.uops = 1;
            c.fp_add_ops = 1;
            c.latency = 1.0;
        }
        Inst::VMul8I32 { .. } => {
            // `vpmulld ymm`: 2 FP uops on Zen 3, 4-cycle latency.
            c.uops = 2;
            c.fp_fma_ops = 2;
            c.latency = 4.0;
        }
        Inst::VReduceAdd8I32 { .. } => {
            // Horizontal 8 x i32 reduction: 4 FP uops + 1 GPR move, 7-cycle latency.
            c.uops = 5;
            c.fp_add_ops = 2;
            c.fp_any_ops = 2;
            c.alu_ops = 1;
            c.latency = 7.0;
        }

        // Vector helpers
        Inst::Splat8 { .. } => {
            c.uops = 1;
            c.fp_add_ops = 1;
            c.latency = 3.0;
        }
        Inst::Zero8 { .. } => {
            // `vxorps` zero-idiom is eliminated at rename (0 exec latency).
            c.uops = 1;
            c.latency = 0.0;
        }
        Inst::VReduceAdd8 { .. } => {
            // Horizontal 8-lane reduction sequence (~6 uops across shuffle + FP add pipes).
            c.uops = 6;
            c.fp_add_ops = 3;
            c.fp_any_ops = 3;
            c.latency = 10.0;
        }

        // Memory loads (2 loads/cycle, L1D hit latency 4 cycles)
        Inst::LoadF32 { .. }
        | Inst::LoadI64 { .. }
        | Inst::LoadI32 { .. }
        | Inst::LoadU8 { .. }
        | Inst::Load8 { .. }
        | Inst::Load8I32 { .. }
        | Inst::Load8U8ToI32 { .. } => {
            c.uops = 1;
            c.load_ops = 1;
            c.latency = 4.0;
        }
        Inst::LoadF16 { .. } | Inst::Load8F16ToF32 { .. } => {
            // F16C load + convert (`vcvtph2ps`): 1 load AGU uop + 1 FP convert uop.
            c.uops = 2;
            c.load_ops = 1;
            c.fp_add_ops = 1;
            c.latency = 4.0;
        }

        // Memory stores & fences (1 store/cycle)
        Inst::StoreF32 { .. }
        | Inst::StoreI64 { .. }
        | Inst::StoreI32 { .. }
        | Inst::StoreU8 { .. }
        | Inst::Store8 { .. }
        | Inst::Store8Stream { .. }
        | Inst::Store8I32 { .. }
        | Inst::Sfence => {
            c.uops = 1;
            c.store_ops = 1;
            c.latency = 1.0;
        }

        // Cache prefetch (1 AGU)
        Inst::Prefetch { .. } => {
            c.uops = 1;
            c.prefetch_ops = 1;
            c.latency = 0.0;
        }
    }
    c
}

/// Estimates the longest loop-carried dependency chain latency (in cycles)
/// across the hot blocks by tracing self-updating accumulator / induction VRegs.
fn estimate_critical_path_cycles(hot_blocks: &[&BasicBlock], has_loop: bool) -> f64 {
    // Collect all instructions in hot blocks in program order.
    let insts: Vec<&Inst> = hot_blocks
        .iter()
        .flat_map(|bb| bb.insts.iter())
        .collect();

    if insts.is_empty() {
        return 0.0;
    }

    if has_loop {
        // Identify VRegs that are both defined and read within the hot loop body
        // (loop-carried accumulators, induction variables, running pointers).
        let mut defined: HashSet<VReg> = HashSet::new();
        let mut used: HashSet<VReg> = HashSet::new();
        for inst in &insts {
            if let Some(d) = inst.dst() {
                defined.insert(d);
            }
            inst.for_each_use(|u| {
                used.insert(u);
            });
        }
        for bb in hot_blocks {
            bb.term.for_each_use(|u| {
                used.insert(u);
            });
        }

        let mut max_recurrence = 0.0_f64;

        // For each candidate loop-carried VReg, propagate arrival times through
        // one full iteration of the loop body to measure its recurrence latency.
        for &seed in defined.intersection(&used) {
            let mut dist: HashMap<VReg, f64> = HashMap::new();
            dist.insert(seed, 0.0);
            let mut seed_updated = false;

            for inst in &insts {
                let mut max_src: Option<f64> = None;
                inst.for_each_use(|u| {
                    if let Some(&d) = dist.get(&u) {
                        max_src = Some(match max_src {
                            Some(cur) => cur.max(d),
                            None => d,
                        });
                    }
                });

                if let Some(src_lat) = max_src {
                    if let Some(dst) = inst.dst() {
                        let next_lat = src_lat + zen3_inst_cost(inst).latency;
                        if dst == seed {
                            seed_updated = true;
                        }
                        dist.insert(dst, next_lat);
                    }
                }
            }

            if seed_updated {
                if let Some(&cycle_lat) = dist.get(&seed) {
                    max_recurrence = max_recurrence.max(cycle_lat);
                }
            }
        }

        if max_recurrence > 0.0 {
            return max_recurrence;
        }
    }

    // Fallback (no loop or no loop-carried recurrence): longest def-use chain.
    let mut depth: HashMap<VReg, f64> = HashMap::new();
    let mut max_chain = 0.0_f64;
    for inst in &insts {
        let mut src_depth = 0.0_f64;
        inst.for_each_use(|u| {
            if let Some(&d) = depth.get(&u) {
                src_depth = src_depth.max(d);
            }
        });
        let out_depth = src_depth + zen3_inst_cost(inst).latency;
        if let Some(dst) = inst.dst() {
            depth.insert(dst, out_depth);
        }
        max_chain = max_chain.max(out_depth);
    }
    max_chain
}

/// Analyzes a Silica `Kernel` against the AMD Zen 3 core microarchitecture model.
#[allow(clippy::too_many_arguments)]
pub fn analyze_zen3(
    kernel: &Kernel,
    max_live_gpr: usize,
    max_live_vec: usize,
    gpr_spills: usize,
    vec_spills: usize,
    budget_violations: &[String],
    code_size_bytes: usize,
    loop_aligned_32: bool,
) -> Zen3Analysis {
    let loop_blocks: Vec<&BasicBlock> = kernel
        .blocks
        .iter()
        .filter(|bb| bb.is_loop_body)
        .collect();
    let has_loop = !loop_blocks.is_empty();
    let hot_blocks: Vec<&BasicBlock> = if has_loop {
        loop_blocks
    } else {
        kernel.blocks.iter().collect()
    };

    let hot_block_ids: HashSet<BlockId> = hot_blocks.iter().map(|bb| bb.id).collect();

    let mut hot_loop_uops: usize = 0;
    let mut alu_ops: usize = 0;
    let mut load_ops: usize = 0;
    let mut store_ops: usize = 0;
    let mut prefetch_ops: usize = 0;
    let mut fp_fma_ops: usize = 0;
    let mut fp_add_ops: usize = 0;
    let mut fp_any_ops: usize = 0;
    let mut fp_div_cycles: f64 = 0.0;
    let mut loop_branches: usize = 0;
    let mut loop_branchless_selects: usize = 0;
    let mut seen_loop_latch = false;

    for bb in &hot_blocks {
        for inst in &bb.insts {
            let cost = zen3_inst_cost(inst);
            hot_loop_uops += cost.uops;
            alu_ops += cost.alu_ops;
            load_ops += cost.load_ops;
            store_ops += cost.store_ops;
            prefetch_ops += cost.prefetch_ops;
            fp_fma_ops += cost.fp_fma_ops;
            fp_add_ops += cost.fp_add_ops;
            fp_any_ops += cost.fp_any_ops;
            fp_div_cycles += cost.fp_div_cycles;
            if cost.is_branchless_select {
                loop_branchless_selects += 1;
            }
        }

        // Account for block terminator uops and distinguish the canonical loop
        // back-edge branch from data-dependent branches inside the hot loop body.
        match bb.term {
            Terminator::Jump(_) => {
                hot_loop_uops += 1;
                alu_ops += 1;
            }
            Terminator::BranchI64 {
                taken, not_taken, ..
            } => {
                // `cmp` + `jcc` macro-fuses into 1 ALU uop on Zen 3.
                hot_loop_uops += 1;
                alu_ops += 1;
                if has_loop {
                    let taken_in = hot_block_ids.contains(&taken);
                    let not_taken_in = hot_block_ids.contains(&not_taken);
                    let is_loop_latch = (taken_in ^ not_taken_in) && !seen_loop_latch;
                    if is_loop_latch {
                        seen_loop_latch = true;
                    } else {
                        loop_branches += 1;
                    }
                } else {
                    loop_branches += 1;
                }
            }
            Terminator::BranchF32 { .. } => {
                // `vucomiss` + `jcc`: 2 uops (FP compare + ALU branch), never a loop counter latch.
                hot_loop_uops += 2;
                fp_add_ops += 1;
                alu_ops += 1;
                loop_branches += 1;
            }
            Terminator::Return(_) => {
                hot_loop_uops += 1;
                alu_ops += 1;
            }
        }
    }

    // Zen 3 core throughput bounds (cycles per iteration):
    // - 6-wide dispatch
    // - 4 ALU pipes/cycle
    // - 2 loads/cycle, 1 store/cycle, 3 AGUs total (loads + stores + prefetches)
    // - 2 FP FMA/Mul pipes/cycle (FP0, FP1)
    // - 2 FP Add/Cmp pipes/cycle (FP2, FP3)
    // - 4 FP pipes total (FP0..FP3)
    let dispatch_cycles = hot_loop_uops as f64 / 6.0;
    let alu_cycles = alu_ops as f64 / 4.0;
    let load_cycles = load_ops as f64 / 2.0;
    let store_cycles = store_ops as f64 / 1.0;
    let agu_cycles = (load_ops + store_ops + prefetch_ops) as f64 / 3.0;
    let fp_fma_cycles = (fp_fma_ops as f64 / 2.0).max(fp_div_cycles);
    let fp_add_cycles = fp_add_ops as f64 / 2.0;
    let fp_all_cycles = (fp_fma_ops + fp_add_ops + fp_any_ops) as f64 / 4.0;

    let throughput_bound_cycles = [
        dispatch_cycles,
        alu_cycles,
        load_cycles,
        store_cycles,
        agu_cycles,
        fp_fma_cycles,
        fp_add_cycles,
        fp_all_cycles,
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);

    let critical_path_cycles = estimate_critical_path_cycles(&hot_blocks, has_loop);

    let est_cycles = throughput_bound_cycles.max(critical_path_cycles);
    let predicted_ipc = if est_cycles > 0.0 {
        (hot_loop_uops as f64 / est_cycles).min(6.0)
    } else {
        0.0
    };

    // Determine primary bottleneck.
    const EPS: f64 = 1e-6;
    let bottleneck = if gpr_spills > 0 || vec_spills > 0 {
        "SPILL_BOUND"
    } else if loop_branches >= 2
        || (loop_branches > 0
            && (loop_branches as f64 / hot_loop_uops.max(1) as f64) >= 0.10
            && critical_path_cycles <= throughput_bound_cycles + 0.01)
    {
        "BRANCH_HEAVY"
    } else if critical_path_cycles > throughput_bound_cycles + 0.01 {
        "DEPENDENCY_LATENCY_BOUND"
    } else if fp_fma_cycles >= throughput_bound_cycles - EPS && fp_fma_cycles > 0.0 {
        "FP_FMA_PORT_BOUND"
    } else if load_cycles >= throughput_bound_cycles - EPS && load_cycles > 0.0 {
        "LOAD_PORT_BOUND"
    } else if store_cycles >= throughput_bound_cycles - EPS && store_cycles > 0.0 {
        "STORE_PORT_BOUND"
    } else if fp_add_cycles >= throughput_bound_cycles - EPS && fp_add_cycles > 0.0 {
        "FP_ADD_PORT_BOUND"
    } else if alu_cycles >= throughput_bound_cycles - EPS && alu_cycles > 0.0 {
        "ALU_PORT_BOUND"
    } else if agu_cycles >= throughput_bound_cycles - EPS && agu_cycles > 0.0 {
        "AGU_PORT_BOUND"
    } else {
        "DISPATCH_BOUND"
    }
    .to_string();

    // Generate actionable, LLM-oriented optimization recommendations.
    let mut recommendations = Vec::new();

    if gpr_spills > 0 || vec_spills > 0 {
        recommendations.push(format!(
            "Register spilling detected (gpr_spills={}, vec_spills={}); reduce live values or unroll factor to stay within 16 YMM / 14 GPR registers",
            gpr_spills, vec_spills
        ));
    }
    if !budget_violations.is_empty() {
        recommendations.push(format!(
            "Register budget violated ({} violation(s)); tighten live ranges or adjust reg_budget",
            budget_violations.len()
        ));
    }
    if vec_spills == 0 && max_live_vec >= 14 {
        recommendations.push(format!(
            "High vector register pressure ({}/16 YMM live); further unrolling risks YMM spills",
            max_live_vec
        ));
    }
    if gpr_spills == 0 && max_live_gpr >= 12 {
        recommendations.push(format!(
            "High GPR pressure ({}/14 allocatable GPRs live); avoid adding extra pointer induction variables",
            max_live_gpr
        ));
    }
    if loop_branches > 0 {
        recommendations.push(format!(
            "Loop has {} branch(es) inside hot body; consider replacing with vcmp/vselect8 (branchless mask blend)",
            loop_branches
        ));
    }
    if has_loop && !loop_aligned_32 {
        recommendations.push(
            "Hot loop header is not 32-byte aligned; add `align 32` for Zen 3 Op Cache (DSB) efficiency"
                .to_string(),
        );
    }
    if critical_path_cycles > throughput_bound_cycles + 0.01 {
        recommendations.push(format!(
            "Critical-path latency ({:.1} cycles) > throughput bound ({:.1} cycles); add independent accumulator chains or unroll the loop",
            critical_path_cycles, throughput_bound_cycles
        ));
    }
    if bottleneck == "LOAD_PORT_BOUND" && prefetch_ops == 0 && load_ops >= 2 {
        recommendations.push(
            "Hot loop is load-port bound (2 loads/cycle on Zen 3); reuse loaded vectors across accumulators or add L1/L2 prefetching for large working sets"
                .to_string(),
        );
    }
    if code_size_bytes > 32 * 1024 {
        recommendations.push(format!(
            "Emitted kernel size ({} bytes) exceeds Zen 3 32 KiB L1I cache; reduce unroll factor",
            code_size_bytes
        ));
    }

    // Whole-kernel non-temporal store ordering check: any `Store8Stream` without `Sfence`.
    let has_store8_stream = kernel
        .blocks
        .iter()
        .any(|bb| bb.insts.iter().any(|inst| matches!(inst, Inst::Store8Stream { .. })));
    let has_sfence = kernel
        .blocks
        .iter()
        .any(|bb| bb.insts.iter().any(|inst| matches!(inst, Inst::Sfence)));
    if has_store8_stream && !has_sfence {
        recommendations.push(
            "Kernel uses non-temporal store8_stream without sfence(); add sfence() after the streaming loop for x86-64 memory-ordering safety"
                .to_string(),
        );
    }

    Zen3Analysis {
        hot_loop_uops,
        alu_cycles,
        load_cycles,
        store_cycles,
        fp_fma_cycles,
        fp_add_cycles,
        throughput_bound_cycles,
        critical_path_cycles,
        predicted_ipc,
        bottleneck,
        loop_branches,
        loop_branchless_selects,
        loop_aligned_32,
        recommendations,
    }
}

// ============================================================================
// 2. Linux `perf_event_open` Hardware Counter Harness
// ============================================================================

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_PERF_EVENT_OPEN: i64 = 298;

const PERF_TYPE_HARDWARE: u32 = 0;
const PERF_TYPE_HW_CACHE: u32 = 3;

const PERF_COUNT_HW_CPU_CYCLES: u64 = 0;
const PERF_COUNT_HW_INSTRUCTIONS: u64 = 1;
const PERF_COUNT_HW_BRANCH_INSTRUCTIONS: u64 = 4;
const PERF_COUNT_HW_BRANCH_MISSES: u64 = 5;

const PERF_COUNT_HW_CACHE_L1D: u64 = 0;
const PERF_COUNT_HW_CACHE_OP_READ: u64 = 0;
const PERF_COUNT_HW_CACHE_RESULT_MISS: u64 = 1;
const PERF_CONFIG_L1D_READ_MISS: u64 = PERF_COUNT_HW_CACHE_L1D
    | (PERF_COUNT_HW_CACHE_OP_READ << 8)
    | (PERF_COUNT_HW_CACHE_RESULT_MISS << 16);

const PERF_FLAG_FD_CLOEXEC: u64 = 1 << 3;

// Bitfield flags inside `perf_event_attr` (little-endian x86-64).
const ATTR_FLAG_DISABLED: u64 = 1 << 0;
const ATTR_FLAG_EXCLUDE_KERNEL: u64 = 1 << 5;
const ATTR_FLAG_EXCLUDE_HV: u64 = 1 << 6;

// `_IO('$', nr)` where `'$' == 0x24`.
const PERF_EVENT_IOC_ENABLE: u64 = 0x2400;
const PERF_EVENT_IOC_DISABLE: u64 = 0x2401;
const PERF_EVENT_IOC_RESET: u64 = 0x2403;

/// Exact ABI layout of Linux `<linux/perf_event.h>` `struct perf_event_attr`
/// up through `PERF_ATTR_SIZE_VER7` (128 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct PerfEventAttr {
    type_: u32,
    size: u32,
    config: u64,
    sample_period_or_freq: u64,
    sample_type: u64,
    read_format: u64,
    flags: u64,
    wakeup_events_or_watermark: u32,
    bp_type: u32,
    bp_addr_or_config1: u64,
    bp_len_or_config2: u64,
    branch_sample_type: u64,
    sample_regs_user: u64,
    sample_stack_user: u32,
    clockid: i32,
    sample_regs_intr: u64,
    aux_watermark: u32,
    sample_max_stack: u16,
    reserved_2: u16,
    aux_sample_size: u32,
    aux_action: u32,
    sig_data: u64,
}

const _: () = assert!(std::mem::size_of::<PerfEventAttr>() == 128);

impl PerfEventAttr {
    fn userspace_counter(type_: u32, config: u64) -> Self {
        Self {
            type_,
            size: std::mem::size_of::<Self>() as u32,
            config,
            sample_period_or_freq: 0,
            sample_type: 0,
            read_format: 0,
            flags: ATTR_FLAG_DISABLED | ATTR_FLAG_EXCLUDE_KERNEL | ATTR_FLAG_EXCLUDE_HV,
            wakeup_events_or_watermark: 0,
            bp_type: 0,
            bp_addr_or_config1: 0,
            bp_len_or_config2: 0,
            branch_sample_type: 0,
            sample_regs_user: 0,
            sample_stack_user: 0,
            clockid: 0,
            sample_regs_intr: 0,
            aux_watermark: 0,
            sample_max_stack: 0,
            reserved_2: 0,
            aux_sample_size: 0,
            aux_action: 0,
            sig_data: 0,
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
extern "C" {
    fn syscall(num: i64, ...) -> i64;
    fn ioctl(fd: i32, request: u64, ...) -> i32;
    fn read(fd: i32, buf: *mut c_void, count: usize) -> isize;
    fn close(fd: i32) -> i32;
}

/// Raw hardware counter readings from a single `PerfSession` measurement window.
#[derive(Debug, Clone, Default)]
pub struct PerfCounters {
    pub cpu_cycles: Option<u64>,
    pub instructions: Option<u64>,
    pub branch_instructions: Option<u64>,
    pub branch_misses: Option<u64>,
    pub l1d_read_misses: Option<u64>,
    pub elapsed_ns: u64,
}

/// Aggregated hardware performance report for a measured kernel benchmark.
#[derive(Debug, Clone)]
pub struct PerfReport {
    pub iters: usize,
    pub elems_per_iter: usize,
    pub total_elems: u64,
    pub elapsed_ns: u64,
    pub counters: PerfCounters,
    pub cycles_per_elem: Option<f64>,
    pub ipc: Option<f64>,
    pub branch_miss_rate: Option<f64>,
    pub l1d_misses_per_1k_elems: Option<f64>,
    pub ns_per_elem: f64,
    pub gflops_or_gelem_s: f64,
}

/// RAII handle to Linux `perf_event_open` file descriptors for userspace
/// hardware performance counters. Any counter that cannot be opened (e.g. due
/// to `perf_event_paranoid` or unsupported PMU event) degrades gracefully to `None`.
pub struct PerfSession {
    fd_cycles: Option<i32>,
    fd_instructions: Option<i32>,
    fd_branches: Option<i32>,
    fd_branch_misses: Option<i32>,
    fd_l1d_read_misses: Option<i32>,
}

impl PerfSession {
    /// Opens userspace hardware counters for the calling thread.
    pub fn open() -> Self {
        Self {
            fd_cycles: Self::open_counter(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES),
            fd_instructions: Self::open_counter(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS),
            fd_branches: Self::open_counter(PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_INSTRUCTIONS),
            fd_branch_misses: Self::open_counter(PERF_TYPE_HARDWARE, PERF_COUNT_HW_BRANCH_MISSES),
            fd_l1d_read_misses: Self::open_counter(PERF_TYPE_HW_CACHE, PERF_CONFIG_L1D_READ_MISS),
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn open_counter(type_: u32, config: u64) -> Option<i32> {
        let attr = PerfEventAttr::userspace_counter(type_, config);
        // SAFETY: `attr` is a valid, 128-byte `perf_event_attr` struct; pid=0 measures
        // the calling thread on any CPU (-1) as an independent counter (group_fd=-1).
        let fd = unsafe {
            syscall(
                SYS_PERF_EVENT_OPEN,
                &attr as *const PerfEventAttr,
                0i32,
                -1i32,
                -1i32,
                PERF_FLAG_FD_CLOEXEC,
            )
        };
        if fd >= 0 {
            Some(fd as i32)
        } else {
            None
        }
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    fn open_counter(_type_: u32, _config: u64) -> Option<i32> {
        None
    }

    fn all_fds(&self) -> [Option<i32>; 5] {
        [
            self.fd_cycles,
            self.fd_instructions,
            self.fd_branches,
            self.fd_branch_misses,
            self.fd_l1d_read_misses,
        ]
    }

    /// Resets all open counters to zero and enables counting.
    pub fn reset_and_enable(&self) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        for fd in self.all_fds().into_iter().flatten() {
            // SAFETY: `fd` is a live perf_event file descriptor owned by `self`.
            unsafe {
                ioctl(fd, PERF_EVENT_IOC_RESET, 0u64);
                ioctl(fd, PERF_EVENT_IOC_ENABLE, 0u64);
            }
        }
    }

    /// Disables all open counters and reads their accumulated 64-bit counts.
    pub fn disable_and_read(&self, elapsed_ns: u64) -> PerfCounters {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        for fd in self.all_fds().into_iter().flatten() {
            // SAFETY: `fd` is a live perf_event file descriptor owned by `self`.
            unsafe {
                ioctl(fd, PERF_EVENT_IOC_DISABLE, 0u64);
            }
        }

        PerfCounters {
            cpu_cycles: Self::read_fd(self.fd_cycles),
            instructions: Self::read_fd(self.fd_instructions),
            branch_instructions: Self::read_fd(self.fd_branches),
            branch_misses: Self::read_fd(self.fd_branch_misses),
            l1d_read_misses: Self::read_fd(self.fd_l1d_read_misses),
            elapsed_ns,
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn read_fd(fd: Option<i32>) -> Option<u64> {
        let fd = fd?;
        let mut value: u64 = 0;
        let size = std::mem::size_of::<u64>();
        // SAFETY: `value` is an 8-byte stack buffer; perf_event reads return a single u64
        // when `read_format == 0`.
        let n = unsafe { read(fd, (&mut value as *mut u64).cast::<c_void>(), size) };
        if n == size as isize {
            Some(value)
        } else {
            None
        }
    }

    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    fn read_fd(_fd: Option<i32>) -> Option<u64> {
        None
    }

    /// Measures `f()` executed `iters` times (processing `elems_per_iter` elements
    /// per call) using a fresh `PerfSession` and wall-clock `Instant`.
    pub fn measure<F: FnMut()>(iters: usize, elems_per_iter: usize, f: F) -> PerfReport {
        let session = Self::open();
        session.run_measure(iters, elems_per_iter, f)
    }

    /// Runs a measurement window on an already-open `PerfSession`.
    pub fn run_measure<F: FnMut()>(
        &self,
        iters: usize,
        elems_per_iter: usize,
        mut f: F,
    ) -> PerfReport {
        self.reset_and_enable();
        let start = Instant::now();
        for _ in 0..iters {
            f();
        }
        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let counters = self.disable_and_read(elapsed_ns);

        let total_elems = (iters as u64).saturating_mul(elems_per_iter as u64);
        let total_elems_f = total_elems as f64;

        let cycles_per_elem = counters.cpu_cycles.and_then(|c| {
            if total_elems > 0 {
                Some(c as f64 / total_elems_f)
            } else {
                None
            }
        });

        let ipc = match (counters.instructions, counters.cpu_cycles) {
            (Some(ins), Some(cyc)) if cyc > 0 => Some(ins as f64 / cyc as f64),
            _ => None,
        };

        let branch_miss_rate = match (counters.branch_misses, counters.branch_instructions) {
            (Some(misses), Some(branches)) if branches > 0 => Some(misses as f64 / branches as f64),
            _ => None,
        };

        let l1d_misses_per_1k_elems = counters.l1d_read_misses.and_then(|m| {
            if total_elems > 0 {
                Some((m as f64) * 1000.0 / total_elems_f)
            } else {
                None
            }
        });

        let ns_per_elem = if total_elems > 0 {
            elapsed_ns as f64 / total_elems_f
        } else {
            0.0
        };

        // Elements / nanosecond == Gelem/s (or GFLOP/s when elems_per_iter counts FLOPs).
        let gflops_or_gelem_s = if elapsed_ns > 0 {
            total_elems_f / elapsed_ns as f64
        } else {
            0.0
        };

        PerfReport {
            iters,
            elems_per_iter,
            total_elems,
            elapsed_ns,
            counters,
            cycles_per_elem,
            ipc,
            branch_miss_rate,
            l1d_misses_per_1k_elems,
            ns_per_elem,
            gflops_or_gelem_s,
        }
    }
}

impl Drop for PerfSession {
    fn drop(&mut self) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        for fd in self.all_fds().into_iter().flatten() {
            // SAFETY: `fd` was opened by `perf_event_open` and is closed exactly once on drop.
            unsafe {
                close(fd);
            }
        }
    }
}

// ============================================================================
// 3. Structured JSON Diagnostic Report
// ============================================================================

/// Summary of register allocation pressure, spills, and budget checks.
#[derive(Debug, Clone)]
pub struct RegAllocSummary {
    pub max_live_gpr: usize,
    pub max_live_vec: usize,
    pub gpr_spills: usize,
    pub vec_spills: usize,
    pub budget_violations: Vec<String>,
}

/// Complete compile-time + static microarchitecture + dynamic perf diagnostic report.
#[derive(Debug, Clone)]
pub struct DiagnosticsReport {
    pub kernel_name: String,
    pub target: String,
    pub compile_time_us: u64,
    pub code_size_bytes: usize,
    pub regalloc: RegAllocSummary,
    pub static_zen3: Zen3Analysis,
    pub dynamic_perf: Option<PerfReport>,
    pub verified: Option<bool>,
    pub resolved_unrolls: Vec<crate::ir::ResolvedUnroll>,
}

impl DiagnosticsReport {
    /// Serializes this diagnostic report as a pretty-printed, valid JSON string.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        out.push_str("{\n");
        let _ = writeln!(out, "  \"kernel_name\": {},", json_str(&self.kernel_name));
        let _ = writeln!(out, "  \"target\": {},", json_str(&self.target));
        let _ = writeln!(out, "  \"compile_time_us\": {},", self.compile_time_us);
        let _ = writeln!(out, "  \"code_size_bytes\": {},", self.code_size_bytes);

        // regalloc
        out.push_str("  \"regalloc\": {\n");
        let _ = writeln!(out, "    \"max_live_gpr\": {},", self.regalloc.max_live_gpr);
        let _ = writeln!(out, "    \"max_live_vec\": {},", self.regalloc.max_live_vec);
        let _ = writeln!(out, "    \"gpr_spills\": {},", self.regalloc.gpr_spills);
        let _ = writeln!(out, "    \"vec_spills\": {},", self.regalloc.vec_spills);
        out.push_str("    \"budget_violations\": ");
        write_json_str_array(&mut out, &self.regalloc.budget_violations, 4);
        out.push('\n');
        out.push_str("  },\n");

        // static_zen3
        let z = &self.static_zen3;
        out.push_str("  \"static_zen3\": {\n");
        let _ = writeln!(out, "    \"hot_loop_uops\": {},", z.hot_loop_uops);
        let _ = writeln!(out, "    \"alu_cycles\": {},", json_f64(z.alu_cycles));
        let _ = writeln!(out, "    \"load_cycles\": {},", json_f64(z.load_cycles));
        let _ = writeln!(out, "    \"store_cycles\": {},", json_f64(z.store_cycles));
        let _ = writeln!(out, "    \"fp_fma_cycles\": {},", json_f64(z.fp_fma_cycles));
        let _ = writeln!(out, "    \"fp_add_cycles\": {},", json_f64(z.fp_add_cycles));
        let _ = writeln!(
            out,
            "    \"throughput_bound_cycles\": {},",
            json_f64(z.throughput_bound_cycles)
        );
        let _ = writeln!(
            out,
            "    \"critical_path_cycles\": {},",
            json_f64(z.critical_path_cycles)
        );
        let _ = writeln!(out, "    \"predicted_ipc\": {},", json_f64(z.predicted_ipc));
        let _ = writeln!(out, "    \"bottleneck\": {},", json_str(&z.bottleneck));
        let _ = writeln!(out, "    \"loop_branches\": {},", z.loop_branches);
        let _ = writeln!(
            out,
            "    \"loop_branchless_selects\": {},",
            z.loop_branchless_selects
        );
        let _ = writeln!(out, "    \"loop_aligned_32\": {},", z.loop_aligned_32);
        out.push_str("    \"recommendations\": ");
        write_json_str_array(&mut out, &z.recommendations, 4);
        out.push('\n');
        out.push_str("  },\n");

        // dynamic_perf
        match &self.dynamic_perf {
            None => {
                out.push_str("  \"dynamic_perf\": null,\n");
            }
            Some(p) => {
                out.push_str("  \"dynamic_perf\": {\n");
                let _ = writeln!(out, "    \"iters\": {},", p.iters);
                let _ = writeln!(out, "    \"elems_per_iter\": {},", p.elems_per_iter);
                let _ = writeln!(out, "    \"total_elems\": {},", p.total_elems);
                let _ = writeln!(out, "    \"elapsed_ns\": {},", p.elapsed_ns);
                out.push_str("    \"counters\": {\n");
                let _ = writeln!(
                    out,
                    "      \"cpu_cycles\": {},",
                    json_opt_u64(p.counters.cpu_cycles)
                );
                let _ = writeln!(
                    out,
                    "      \"instructions\": {},",
                    json_opt_u64(p.counters.instructions)
                );
                let _ = writeln!(
                    out,
                    "      \"branch_instructions\": {},",
                    json_opt_u64(p.counters.branch_instructions)
                );
                let _ = writeln!(
                    out,
                    "      \"branch_misses\": {},",
                    json_opt_u64(p.counters.branch_misses)
                );
                let _ = writeln!(
                    out,
                    "      \"l1d_read_misses\": {},",
                    json_opt_u64(p.counters.l1d_read_misses)
                );
                let _ = writeln!(out, "      \"elapsed_ns\": {}", p.counters.elapsed_ns);
                out.push_str("    },\n");
                let _ = writeln!(
                    out,
                    "    \"cycles_per_elem\": {},",
                    json_opt_f64(p.cycles_per_elem)
                );
                let _ = writeln!(out, "    \"ipc\": {},", json_opt_f64(p.ipc));
                let _ = writeln!(
                    out,
                    "    \"branch_miss_rate\": {},",
                    json_opt_f64(p.branch_miss_rate)
                );
                let _ = writeln!(
                    out,
                    "    \"l1d_misses_per_1k_elems\": {},",
                    json_opt_f64(p.l1d_misses_per_1k_elems)
                );
                let _ = writeln!(out, "    \"ns_per_elem\": {},", json_f64(p.ns_per_elem));
                let _ = writeln!(
                    out,
                    "    \"gflops_or_gelem_s\": {}",
                    json_f64(p.gflops_or_gelem_s)
                );
                out.push_str("  },\n");
            }
        }

        // verified
        let verified_str = match self.verified {
            Some(true) => "true",
            Some(false) => "false",
            None => "null",
        };
        let _ = writeln!(out, "  \"verified\": {},", verified_str);

        // resolved_unrolls
        if self.resolved_unrolls.is_empty() {
            out.push_str("  \"resolved_unrolls\": []\n");
        } else {
            out.push_str("  \"resolved_unrolls\": [\n");
            for (i, u) in self.resolved_unrolls.iter().enumerate() {
                let _ = write!(
                    out,
                    "    {{\"name\": {}, \"factor\": {}, \"reason\": {}}}",
                    json_str(&u.name),
                    u.factor,
                    json_str(&u.reason),
                );
                if i + 1 < self.resolved_unrolls.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            out.push_str("  ]\n");
        }
        out.push('}');
        out
    }
}

/// Escapes a string as a valid JSON string literal.
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{:.4}", v)
    } else {
        "null".to_string()
    }
}

fn json_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) => json_f64(x),
        None => "null".to_string(),
    }
}

fn json_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    }
}

fn write_json_str_array(out: &mut String, items: &[String], indent: usize) {
    if items.is_empty() {
        out.push_str("[]");
        return;
    }
    out.push_str("[\n");
    let pad = " ".repeat(indent + 2);
    for (i, item) in items.iter().enumerate() {
        out.push_str(&pad);
        out.push_str(&json_str(item));
        if i + 1 < items.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str(&" ".repeat(indent));
    out.push(']');
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{CmpOp, RegBudget, Type};

    fn make_dot_kernel(unroll: usize) -> Kernel {
        // VRegs:
        // 0: ptr_a, 1: ptr_b, 2: idx, 3: len
        // 4..4+unroll: acc_k (loop-carried accumulators)
        // followed by temp loads va_k, vb_k
        let mut vreg_types = vec![Type::PtrF32, Type::PtrF32, Type::I64, Type::I64];
        let mut accs = Vec::new();
        for _ in 0..unroll {
            accs.push(VReg(vreg_types.len() as u32));
            vreg_types.push(Type::Vec8F);
        }

        let mut loop_insts = Vec::new();
        for (k, &acc) in accs.iter().enumerate() {
            let va = VReg(vreg_types.len() as u32);
            vreg_types.push(Type::Vec8F);
            let vb = VReg(vreg_types.len() as u32);
            vreg_types.push(Type::Vec8F);

            let disp = (k as i32) * 32;
            loop_insts.push(Inst::Load8 {
                dst: va,
                base: VReg(0),
                index: Some(VReg(2)),
                scale: 4,
                disp,
                aligned: false,
            });
            loop_insts.push(Inst::Load8 {
                dst: vb,
                base: VReg(1),
                index: Some(VReg(2)),
                scale: 4,
                disp,
                aligned: false,
            });
            loop_insts.push(Inst::VFma8 {
                dst: acc,
                a: va,
                b: vb,
                c: acc,
            });
        }
        loop_insts.push(Inst::AddImmI64 {
            dst: VReg(2),
            a: VReg(2),
            imm: (unroll as i32) * 8,
        });

        let bb_loop = BasicBlock {
            id: BlockId(0),
            label: "loop".to_string(),
            align: Some(32),
            is_loop_body: true,
            insts: loop_insts,
            term: Terminator::BranchI64 {
                op: CmpOp::Lt,
                lhs: VReg(2),
                rhs: VReg(3),
                prob_taken: 0.99,
                taken: BlockId(0),
                not_taken: BlockId(1),
            },
        };
        let bb_exit = BasicBlock {
            id: BlockId(1),
            label: "exit".to_string(),
            align: None,
            is_loop_body: false,
            insts: vec![],
            term: Terminator::Return(None),
        };

        Kernel {
            name: format!("dot_u{}", unroll),
            target: "zen3-avx2".to_string(),
            budget: RegBudget::default(),
            params: vec![],
            ret_ty: Type::Void,
            vreg_types,
            blocks: vec![bb_loop, bb_exit],
            resolved_unrolls: vec![],
        }
    }

    #[test]
    fn test_perf_event_attr_size() {
        assert_eq!(std::mem::size_of::<PerfEventAttr>(), 128);
    }

    #[test]
    fn test_zen3_single_accum_is_latency_bound() {
        let kernel = make_dot_kernel(1);
        let analysis = analyze_zen3(&kernel, 4, 3, 0, 0, &[], 64, true);

        // 2 loads + 1 FMA + 1 add_imm + 1 fused branch = 5 uops.
        assert_eq!(analysis.hot_loop_uops, 5);
        assert_eq!(analysis.loop_branches, 0);
        assert!((analysis.load_cycles - 1.0).abs() < 1e-6);
        assert!((analysis.fp_fma_cycles - 0.5).abs() < 1e-6);
        assert!((analysis.critical_path_cycles - 4.0).abs() < 1e-6);
        assert_eq!(analysis.bottleneck, "DEPENDENCY_LATENCY_BOUND");
        assert!(analysis
            .recommendations
            .iter()
            .any(|r| r.contains("Critical-path latency")));
    }

    #[test]
    fn test_zen3_four_accum_saturates_loads() {
        let kernel = make_dot_kernel(4);
        let analysis = analyze_zen3(&kernel, 4, 12, 0, 0, &[], 128, true);

        // 8 loads (4.0 cyc) + 4 FMAs (2.0 cyc) + 1 add_imm + 1 branch = 14 uops.
        assert_eq!(analysis.hot_loop_uops, 14);
        assert!((analysis.load_cycles - 4.0).abs() < 1e-6);
        assert!((analysis.fp_fma_cycles - 2.0).abs() < 1e-6);
        assert!((analysis.critical_path_cycles - 4.0).abs() < 1e-6);
        assert!((analysis.throughput_bound_cycles - 4.0).abs() < 1e-6);
        assert_eq!(analysis.bottleneck, "LOAD_PORT_BOUND");
        assert!(analysis.predicted_ipc > 3.0);
    }

    #[test]
    fn test_zen3_branch_and_spill_diagnostics() {
        let bb_hdr = BasicBlock {
            id: BlockId(0),
            label: "hdr".to_string(),
            align: None,
            is_loop_body: true,
            insts: vec![Inst::LoadF32 {
                dst: VReg(1),
                base: VReg(0),
                index: None,
                scale: 1,
                disp: 0,
            }],
            term: Terminator::BranchF32 {
                op: CmpOp::Gt,
                lhs: VReg(1),
                rhs: VReg(2),
                prob_taken: 0.5,
                taken: BlockId(1),
                not_taken: BlockId(2),
            },
        };
        let bb_then = BasicBlock {
            id: BlockId(1),
            label: "then".to_string(),
            align: None,
            is_loop_body: true,
            insts: vec![Inst::AddF32 {
                dst: VReg(3),
                a: VReg(3),
                b: VReg(1),
            }],
            term: Terminator::Jump(BlockId(2)),
        };
        let bb_latch = BasicBlock {
            id: BlockId(2),
            label: "latch".to_string(),
            align: None,
            is_loop_body: true,
            insts: vec![Inst::AddImmI64 {
                dst: VReg(4),
                a: VReg(4),
                imm: 1,
            }],
            term: Terminator::BranchI64 {
                op: CmpOp::Lt,
                lhs: VReg(4),
                rhs: VReg(5),
                prob_taken: 0.99,
                taken: BlockId(0),
                not_taken: BlockId(3),
            },
        };
        let bb_exit = BasicBlock {
            id: BlockId(3),
            label: "exit".to_string(),
            align: None,
            is_loop_body: false,
            insts: vec![],
            term: Terminator::Return(None),
        };
        let kernel = Kernel {
            name: "branchy".to_string(),
            target: "zen3-avx2".to_string(),
            budget: RegBudget::default(),
            params: vec![],
            ret_ty: Type::Void,
            vreg_types: vec![
                Type::PtrF32,
                Type::F32,
                Type::F32,
                Type::F32,
                Type::I64,
                Type::I64,
            ],
            blocks: vec![bb_hdr, bb_then, bb_latch, bb_exit],
            resolved_unrolls: vec![],
        };

        let spilled = analyze_zen3(&kernel, 6, 16, 0, 2, &["vec > 14".to_string()], 96, false);
        assert_eq!(spilled.bottleneck, "SPILL_BOUND");
        assert_eq!(spilled.loop_branches, 1);
        assert!(spilled
            .recommendations
            .iter()
            .any(|r| r.contains("vcmp/vselect8")));
        assert!(spilled
            .recommendations
            .iter()
            .any(|r| r.contains("align 32")));
    }

    #[test]
    fn test_zen3_store8_stream_requires_sfence_recommendation() {
        let make_stream_kernel = |include_sfence: bool| {
            let bb_loop = BasicBlock {
                id: BlockId(0),
                label: "loop".to_string(),
                align: Some(32),
                is_loop_body: true,
                insts: vec![
                    Inst::Load8 {
                        dst: VReg(4),
                        base: VReg(0),
                        index: Some(VReg(2)),
                        scale: 4,
                        disp: 0,
                        aligned: true,
                    },
                    Inst::Store8Stream {
                        base: VReg(1),
                        index: Some(VReg(2)),
                        scale: 4,
                        disp: 0,
                        val: VReg(4),
                    },
                    Inst::AddImmI64 {
                        dst: VReg(2),
                        a: VReg(2),
                        imm: 8,
                    },
                ],
                term: Terminator::BranchI64 {
                    op: CmpOp::Lt,
                    lhs: VReg(2),
                    rhs: VReg(3),
                    prob_taken: 0.99,
                    taken: BlockId(0),
                    not_taken: BlockId(1),
                },
            };
            let bb_exit = BasicBlock {
                id: BlockId(1),
                label: "exit".to_string(),
                align: None,
                is_loop_body: false,
                insts: if include_sfence {
                    vec![Inst::Sfence]
                } else {
                    vec![]
                },
                term: Terminator::Return(None),
            };
            Kernel {
                name: "stream_copy".to_string(),
                target: "zen3-avx2".to_string(),
                budget: RegBudget::default(),
                params: vec![],
                ret_ty: Type::Void,
                vreg_types: vec![
                    Type::PtrF32,
                    Type::PtrF32,
                    Type::I64,
                    Type::I64,
                    Type::Vec8F,
                ],
                blocks: vec![bb_loop, bb_exit],
                resolved_unrolls: vec![],
            }
        };

        let expected_msg = "Kernel uses non-temporal store8_stream without sfence(); add sfence() after the streaming loop for x86-64 memory-ordering safety";

        let without_fence = analyze_zen3(&make_stream_kernel(false), 4, 1, 0, 0, &[], 64, true);
        assert!(without_fence
            .recommendations
            .iter()
            .any(|r| r == expected_msg));

        let with_fence = analyze_zen3(&make_stream_kernel(true), 4, 1, 0, 0, &[], 68, true);
        assert!(!with_fence
            .recommendations
            .iter()
            .any(|r| r == expected_msg));
    }

    #[test]
    fn test_diagnostics_report_json_validity() {
        let kernel = make_dot_kernel(1);
        let static_zen3 = analyze_zen3(&kernel, 4, 3, 0, 0, &[], 64, true);
        let report = DiagnosticsReport {
            kernel_name: "dot \"quoted\"\\test".to_string(),
            target: "zen3-avx2".to_string(),
            compile_time_us: 142,
            code_size_bytes: 64,
            regalloc: RegAllocSummary {
                max_live_gpr: 4,
                max_live_vec: 3,
                gpr_spills: 0,
                vec_spills: 0,
                budget_violations: vec![],
            },
            static_zen3,
            dynamic_perf: Some(PerfReport {
                iters: 10,
                elems_per_iter: 1024,
                total_elems: 10240,
                elapsed_ns: 2000,
                counters: PerfCounters {
                    cpu_cycles: Some(8000),
                    instructions: Some(16000),
                    branch_instructions: Some(1280),
                    branch_misses: Some(4),
                    l1d_read_misses: Some(12),
                    elapsed_ns: 2000,
                },
                cycles_per_elem: Some(0.78125),
                ipc: Some(2.0),
                branch_miss_rate: Some(0.003125),
                l1d_misses_per_1k_elems: Some(1.171875),
                ns_per_elem: 0.1953125,
                gflops_or_gelem_s: 5.12,
            }),
            verified: Some(true),
            resolved_unrolls: vec![crate::ir::ResolvedUnroll {
                name: "U".to_string(),
                factor: 4,
                reason: "ilp=8 & 64B cache_line".to_string(),
            }],
        };

        let json = report.to_json();
        assert!(json.starts_with('{'));
        assert!(json.ends_with('}'));
        assert!(json.contains("\"kernel_name\": \"dot \\\"quoted\\\"\\\\test\""));
        assert!(json.contains("\"static_zen3\": {"));
        assert!(json.contains("\"dynamic_perf\": {"));
        assert!(json.contains("\"verified\": true"));
        assert!(json.contains("\"resolved_unrolls\": ["));
        assert!(json.contains("\"name\": \"U\", \"factor\": 4, \"reason\": \"ilp=8 & 64B cache_line\""));
        assert!(!json.contains("NaN"));
        assert!(!json.contains("inf"));

        // Verify balanced braces and brackets outside string literals.
        let mut depth_brace = 0i32;
        let mut depth_bracket = 0i32;
        let mut in_str = false;
        let mut escaped = false;
        for ch in json.chars() {
            if in_str {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_str = false;
                }
            } else {
                match ch {
                    '"' => in_str = true,
                    '{' => depth_brace += 1,
                    '}' => depth_brace -= 1,
                    '[' => depth_bracket += 1,
                    ']' => depth_bracket -= 1,
                    _ => {}
                }
                assert!(depth_brace >= 0 && depth_bracket >= 0);
            }
        }
        assert!(!in_str);
        assert_eq!(depth_brace, 0);
        assert_eq!(depth_bracket, 0);
    }

    #[test]
    fn test_perf_session_smoke() {
        let mut acc = 0u64;
        let report = PerfSession::measure(200, 64, || {
            let mut local = std::hint::black_box(1u64);
            for i in 0..64u64 {
                local = local.wrapping_mul(6364136223846793005).wrapping_add(i);
            }
            acc = acc.wrapping_add(std::hint::black_box(local));
        });
        std::hint::black_box(acc);

        assert_eq!(report.iters, 200);
        assert_eq!(report.elems_per_iter, 64);
        assert_eq!(report.total_elems, 12_800);
        assert!(report.elapsed_ns > 0);
        assert!(report.ns_per_elem > 0.0);
        assert!(report.gflops_or_gelem_s > 0.0);
        if let Some(cycles) = report.counters.cpu_cycles {
            assert!(cycles > 0);
        }
        if let Some(ipc) = report.ipc {
            assert!(ipc > 0.0);
        }
    }
}
