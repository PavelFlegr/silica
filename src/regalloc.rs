//! Deterministic linear-scan register allocator for Silica IR.
//!
//! Computes live intervals across linearized basic blocks, extends intervals
//! live across backward branches (loops) to the loop end, allocates caller-saved
//! GPRs before callee-saved GPRs, reserves scratch registers for codegen, and
//! reports explicit register pressure budget violations.

use std::collections::HashMap;

use crate::ir::{BlockId, Kernel, Terminator};
use crate::x86_enc::{Gpr, Ymm};

/// Scratch GPR reserved for codegen temporaries and spill reloads.
pub const SCRATCH_GPR: Gpr = Gpr::R11;
/// First scratch YMM reserved for codegen temporaries and spill reloads.
pub const SCRATCH_YMM_0: Ymm = Ymm::Ymm14;
/// Second scratch YMM reserved for codegen temporaries and spill reloads.
pub const SCRATCH_YMM_1: Ymm = Ymm::Ymm15;

/// Allocatable GPR pool: caller-saved first, then callee-saved.
/// `Rsp`, `Rbp`, and `R11` (scratch) are never allocated.
const GPR_POOL: [Gpr; 13] = [
    // Caller-saved (System V AMD64)
    Gpr::Rax,
    Gpr::Rcx,
    Gpr::Rdx,
    Gpr::Rsi,
    Gpr::Rdi,
    Gpr::R8,
    Gpr::R9,
    Gpr::R10,
    // Callee-saved (System V AMD64)
    Gpr::Rbx,
    Gpr::R12,
    Gpr::R13,
    Gpr::R14,
    Gpr::R15,
];

/// Allocatable YMM pool (`Ymm0..Ymm13`). `Ymm14` and `Ymm15` are reserved scratch.
const YMM_POOL: [Ymm; 14] = [
    Ymm::Ymm0,
    Ymm::Ymm1,
    Ymm::Ymm2,
    Ymm::Ymm3,
    Ymm::Ymm4,
    Ymm::Ymm5,
    Ymm::Ymm6,
    Ymm::Ymm7,
    Ymm::Ymm8,
    Ymm::Ymm9,
    Ymm::Ymm10,
    Ymm::Ymm11,
    Ymm::Ymm12,
    Ymm::Ymm13,
];

fn is_callee_saved(gpr: Gpr) -> bool {
    matches!(gpr, Gpr::Rbx | Gpr::R12 | Gpr::R13 | Gpr::R14 | Gpr::R15)
}

/// Physical storage assigned to a virtual register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Location {
    Gpr(Gpr),
    Ymm(Ymm),
    SpillGpr(i32),
    SpillYmm(i32),
}

/// Complete register allocation result and pressure telemetry for a kernel.
#[derive(Debug, Clone)]
pub struct RegAllocResult {
    /// Physical location indexed by `VReg.0`.
    pub locations: Vec<Location>,
    /// Callee-saved GPRs actually assigned (in canonical pool order).
    pub callee_saved_used: Vec<Gpr>,
    /// 16-byte-aligned stack frame size (in bytes) required for spills.
    pub stack_frame_size: i32,
    /// Peak simultaneously live GPR virtual registers.
    pub max_live_gpr: usize,
    /// Peak simultaneously live vector/scalar-float virtual registers.
    pub max_live_vec: usize,
    /// Number of GPR virtual registers spilled to stack slots.
    pub gpr_spills: usize,
    /// Number of vector virtual registers spilled to stack slots.
    pub vec_spills: usize,
    /// Human-readable diagnostics if `kernel.budget` limits were exceeded.
    pub budget_violations: Vec<String>,
}

#[derive(Debug, Clone, Copy)]
struct LiveInterval {
    vreg: usize,
    start: usize,
    end: usize,
}

#[derive(Debug, Clone, Copy)]
struct ActiveEntry {
    vreg: usize,
    end: usize,
    pool_idx: usize,
}

/// Run linear-scan register allocation on `kernel`.
pub fn allocate(kernel: &Kernel) -> RegAllocResult {
    let num_vregs = kernel.vreg_types.len();

    // 1. Compute initial live intervals across linearized program points.
    // Point 0 is kernel entry (parameter definitions).
    let mut starts = vec![usize::MAX; num_vregs];
    let mut ends = vec![0usize; num_vregs];

    let record = |v: usize, pos: usize, starts: &mut [usize], ends: &mut [usize]| {
        if v < starts.len() {
            if pos < starts[v] {
                starts[v] = pos;
            }
            if pos > ends[v] {
                ends[v] = pos;
            }
        }
    };

    for param in &kernel.params {
        record(param.vreg.0 as usize, 0, &mut starts, &mut ends);
    }

    let mut block_index: HashMap<BlockId, usize> = HashMap::with_capacity(kernel.blocks.len());
    for (bi, block) in kernel.blocks.iter().enumerate() {
        block_index.insert(block.id, bi);
    }

    let mut block_starts = vec![0usize; kernel.blocks.len()];
    let mut block_ends = vec![0usize; kernel.blocks.len()];
    let mut pos = 0usize;

    for (bi, block) in kernel.blocks.iter().enumerate() {
        block_starts[bi] = pos + 1;
        for inst in &block.insts {
            pos += 1;
            inst.for_each_use(|u| record(u.0 as usize, pos, &mut starts, &mut ends));
            if let Some(d) = inst.dst() {
                record(d.0 as usize, pos, &mut starts, &mut ends);
            }
        }
        pos += 1;
        block.term.for_each_use(|u| record(u.0 as usize, pos, &mut starts, &mut ends));
        block_ends[bi] = pos;
    }

    // 2. Collect all backward edges (loops) and extend intervals live across them.
    let mut back_edges: Vec<(usize, usize)> = Vec::new();
    for (bi, block) in kernel.blocks.iter().enumerate() {
        let mut check_target = |target: BlockId| {
            if let Some(&target_bi) = block_index.get(&target) {
                if target_bi <= bi {
                    back_edges.push((block_starts[target_bi], block_ends[bi]));
                }
            }
        };
        match block.term {
            Terminator::Jump(t) => check_target(t),
            Terminator::BranchI64 { taken, not_taken, .. }
            | Terminator::BranchF32 { taken, not_taken, .. } => {
                check_target(taken);
                check_target(not_taken);
            }
            Terminator::Return(_) => {}
        }
    }

    // Fixed-point loop extension handles arbitrarily nested loops cleanly.
    let mut changed = true;
    while changed {
        changed = false;
        for &(loop_start, loop_end) in &back_edges {
            for v in 0..num_vregs {
                if starts[v] == usize::MAX {
                    continue;
                }
                // Any value defined before the loop and still live at or after
                // the loop header must remain live through the entire loop.
                if starts[v] < loop_start && ends[v] >= loop_start && ends[v] < loop_end {
                    ends[v] = loop_end;
                    changed = true;
                }
            }
        }
    }

    // 3. Partition live intervals by register class (GPR vs Vec).
    let mut gpr_intervals = Vec::new();
    let mut vec_intervals = Vec::new();

    for (v, &ty) in kernel.vreg_types.iter().enumerate() {
        if starts[v] == usize::MAX {
            continue;
        }
        let iv = LiveInterval {
            vreg: v,
            start: starts[v],
            end: ends[v],
        };
        if ty.is_gpr() {
            gpr_intervals.push(iv);
        } else if ty.is_vec() {
            vec_intervals.push(iv);
        }
    }

    let max_live_gpr = compute_max_live(&gpr_intervals);
    let max_live_vec = compute_max_live(&vec_intervals);

    // 4. Linear-scan allocation per register class.
    let mut locations = vec![Location::Gpr(Gpr::Rax); num_vregs];
    for (v, &ty) in kernel.vreg_types.iter().enumerate() {
        if ty.is_vec() {
            locations[v] = Location::Ymm(Ymm::Ymm0);
        }
    }

    let (gpr_assigns, gpr_spilled_vregs) = linear_scan(&mut gpr_intervals, GPR_POOL.len());
    let (vec_assigns, vec_spilled_vregs) = linear_scan(&mut vec_intervals, YMM_POOL.len());

    let mut callee_saved_mask = [false; GPR_POOL.len()];
    for (vreg, pool_idx) in gpr_assigns {
        let gpr = GPR_POOL[pool_idx];
        locations[vreg] = Location::Gpr(gpr);
        if is_callee_saved(gpr) {
            callee_saved_mask[pool_idx] = true;
        }
    }

    for (vreg, pool_idx) in vec_assigns {
        locations[vreg] = Location::Ymm(YMM_POOL[pool_idx]);
    }

    // 5. Assign stack spill slots (32-byte YMM slots first, then 8-byte GPR slots).
    let mut frame_offset = 0i32;
    for &vreg in &vec_spilled_vregs {
        locations[vreg] = Location::SpillYmm(frame_offset);
        frame_offset += 32;
    }
    for &vreg in &gpr_spilled_vregs {
        locations[vreg] = Location::SpillGpr(frame_offset);
        frame_offset += 8;
    }

    // Align stack frame size up to 16 bytes for System V AMD64 ABI compliance.
    let stack_frame_size = (frame_offset + 15) & !15;

    let callee_saved_used: Vec<Gpr> = GPR_POOL
        .iter()
        .enumerate()
        .filter(|&(i, _)| callee_saved_mask[i])
        .map(|(_, &gpr)| gpr)
        .collect();

    // 6. Check explicit register budgets.
    let mut budget_violations = Vec::new();
    if let Some(limit) = kernel.budget.max_live_gpr {
        if max_live_gpr > limit {
            budget_violations.push(format!(
                "kernel '{}': max_live_gpr ({}) exceeds budget max_live_gpr ({})",
                kernel.name, max_live_gpr, limit
            ));
        }
    }
    if let Some(limit) = kernel.budget.max_live_vec {
        if max_live_vec > limit {
            budget_violations.push(format!(
                "kernel '{}': max_live_vec ({}) exceeds budget max_live_vec ({})",
                kernel.name, max_live_vec, limit
            ));
        }
    }

    RegAllocResult {
        locations,
        callee_saved_used,
        stack_frame_size,
        max_live_gpr,
        max_live_vec,
        gpr_spills: gpr_spilled_vregs.len(),
        vec_spills: vec_spilled_vregs.len(),
        budget_violations,
    }
}

/// Exact peak simultaneous live count using a sweep-line over `[start, end]` inclusive.
fn compute_max_live(intervals: &[LiveInterval]) -> usize {
    if intervals.is_empty() {
        return 0;
    }
    // Events: (pos, delta). End events happen at `end + 1` so an interval
    // ending at `p` and another starting at `p` both count as live at `p`.
    let mut events: Vec<(usize, isize)> = Vec::with_capacity(intervals.len() * 2);
    for iv in intervals {
        events.push((iv.start, 1));
        events.push((iv.end + 1, -1));
    }
    // At the same position, process decrements (-1) before increments (+1).
    events.sort_unstable_by_key(|&(pos, delta)| (pos, delta));

    let mut cur = 0isize;
    let mut peak = 0usize;
    for (_, delta) in events {
        cur += delta;
        if cur as usize > peak {
            peak = cur as usize;
        }
    }
    peak
}

/// Classic Poletto-Sarkar linear scan with conservative expiration (`end < cur.start`)
/// so a destination never aliases a source operand dying at the same instruction.
fn linear_scan(
    intervals: &mut [LiveInterval],
    pool_size: usize,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    intervals.sort_unstable_by_key(|iv| (iv.start, iv.end, iv.vreg));

    let mut in_use = vec![false; pool_size];
    let mut active: Vec<ActiveEntry> = Vec::with_capacity(pool_size);
    let mut assigned: HashMap<usize, usize> = HashMap::with_capacity(intervals.len());
    let mut spilled: Vec<usize> = Vec::new();

    for &cur in intervals.iter() {
        // Expire intervals that ended strictly before `cur.start`.
        let mut i = 0;
        while i < active.len() {
            if active[i].end < cur.start {
                in_use[active[i].pool_idx] = false;
                active.remove(i);
            } else {
                i += 1;
            }
        }

        // Always pick the lowest-indexed free register so caller-saved GPRs
        // are preferred over callee-saved GPRs.
        if let Some(pool_idx) = in_use.iter().position(|&used| !used) {
            in_use[pool_idx] = true;
            assigned.insert(cur.vreg, pool_idx);
            insert_active_sorted(&mut active, ActiveEntry {
                vreg: cur.vreg,
                end: cur.end,
                pool_idx,
            });
        } else if let Some(&last) = active.last() {
            // Spill whichever interval ends farthest in the future.
            if last.end > cur.end {
                active.pop();
                assigned.remove(&last.vreg);
                spilled.push(last.vreg);

                assigned.insert(cur.vreg, last.pool_idx);
                insert_active_sorted(&mut active, ActiveEntry {
                    vreg: cur.vreg,
                    end: cur.end,
                    pool_idx: last.pool_idx,
                });
            } else {
                spilled.push(cur.vreg);
            }
        } else {
            spilled.push(cur.vreg);
        }
    }

    let mut assign_vec: Vec<(usize, usize)> = assigned.into_iter().collect();
    assign_vec.sort_unstable_by_key(|&(vreg, _)| vreg);
    spilled.sort_unstable();
    (assign_vec, spilled)
}

fn insert_active_sorted(active: &mut Vec<ActiveEntry>, entry: ActiveEntry) {
    let pos = active.partition_point(|e| e.end <= entry.end);
    active.insert(pos, entry);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{BasicBlock, CmpOp, Inst, Param, RegBudget, Type, VReg};

    #[test]
    fn loop_carried_and_invariant_live_intervals_do_not_collide() {
        // Preheader defines v0 (ptr), v1 (n), v2 (i=0), v3 (inv_const=42).
        // Loop body uses v0, v2, v3, updates v2, and branches back to loop header.
        // Exit uses v2.
        // Crucially, v4 (a temp defined AFTER v3's last lexical use inside the loop)
        // must NOT reuse v3's register because v3 is live across the back-edge!
        let kernel = Kernel {
            name: "loop_test".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget::default(),
            params: vec![
                Param {
                    name: "ptr".into(),
                    ty: Type::PtrI64,
                    vreg: VReg(0),
                    access: None,
                    align: None,
                    disjoint_from: vec![],
                },
                Param {
                    name: "n".into(),
                    ty: Type::I64,
                    vreg: VReg(1),
                    access: None,
                    align: None,
                    disjoint_from: vec![],
                },
            ],
            ret_ty: Type::I64,
            vreg_types: vec![
                Type::PtrI64, // v0: ptr
                Type::I64,    // v1: n
                Type::I64,    // v2: i
                Type::I64,    // v3: loop-invariant constant
                Type::I64,    // v4: temp computed after v3's use in loop
                Type::I64,    // v5: acc
            ],
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    label: "entry".into(),
                    align: None,
                    is_loop_body: false,
                    insts: vec![
                        Inst::ConstI64 { dst: VReg(2), val: 0 },
                        Inst::ConstI64 { dst: VReg(3), val: 42 },
                        Inst::ConstI64 { dst: VReg(5), val: 0 },
                    ],
                    term: Terminator::Jump(BlockId(1)),
                },
                BasicBlock {
                    id: BlockId(1),
                    label: "loop".into(),
                    align: Some(32),
                    is_loop_body: true,
                    insts: vec![
                        // v3 is used early in the loop body
                        Inst::AddI64 { dst: VReg(5), a: VReg(5), b: VReg(3) },
                        // v4 is defined & used AFTER v3's only lexical use
                        Inst::LoadI64 {
                            dst: VReg(4),
                            base: VReg(0),
                            index: Some(VReg(2)),
                            scale: 8,
                            disp: 0,
                        },
                        Inst::AddI64 { dst: VReg(5), a: VReg(5), b: VReg(4) },
                        Inst::AddImmI64 { dst: VReg(2), a: VReg(2), imm: 1 },
                    ],
                    term: Terminator::BranchI64 {
                        op: CmpOp::Lt,
                        lhs: VReg(2),
                        rhs: VReg(1),
                        prob_taken: 0.99,
                        taken: BlockId(1),
                        not_taken: BlockId(2),
                    },
                },
                BasicBlock {
                    id: BlockId(2),
                    label: "exit".into(),
                    align: None,
                    is_loop_body: false,
                    insts: vec![],
                    term: Terminator::Return(Some(VReg(5))),
                },
            ],
            resolved_unrolls: Vec::new(),
        };

        let res = allocate(&kernel);
        assert_eq!(res.gpr_spills, 0);
        assert_eq!(res.stack_frame_size, 0);
        assert!(res.callee_saved_used.is_empty());
        // v3 must stay live through the entire loop and therefore cannot share a register with v4!
        assert_ne!(res.locations[3], res.locations[4]);
        assert_ne!(res.locations[0], res.locations[4]);
        assert_ne!(res.locations[1], res.locations[4]);
    }

    #[test]
    fn callee_saved_tracking_and_spills_and_budget_violations() {
        // Create 15 simultaneously live GPRs (> 8 caller-saved, > 13 total -> 2 spills)
        // and 10 simultaneously live Vecs with a budget of max_live_gpr=8, max_live_vec=8.
        let mut vreg_types = Vec::new();
        let mut insts = Vec::new();

        for i in 0..15u32 {
            vreg_types.push(Type::I64);
            insts.push(Inst::ConstI64 { dst: VReg(i), val: i as i64 });
        }
        for i in 15..25u32 {
            vreg_types.push(Type::Vec8F);
            insts.push(Inst::Zero8 { dst: VReg(i) });
        }
        // Keep all 15 GPRs and 10 Vecs live until the end by chaining adds.
        vreg_types.push(Type::I64);
        let gpr_acc = VReg(25);
        insts.push(Inst::Mov { dst: gpr_acc, src: VReg(0) });
        for i in 1..15u32 {
            insts.push(Inst::AddI64 { dst: gpr_acc, a: gpr_acc, b: VReg(i) });
        }
        vreg_types.push(Type::Vec8F);
        let vec_acc = VReg(26);
        insts.push(Inst::Mov { dst: vec_acc, src: VReg(15) });
        for i in 16..25u32 {
            insts.push(Inst::VAdd8 { dst: vec_acc, a: vec_acc, b: VReg(i) });
        }

        let kernel = Kernel {
            name: "pressure_test".into(),
            target: "x86_64-avx2".into(),
            budget: RegBudget {
                max_live_gpr: Some(8),
                max_live_vec: Some(8),
            },
            params: vec![],
            ret_ty: Type::I64,
            vreg_types,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                label: "entry".into(),
                align: None,
                is_loop_body: false,
                insts,
                term: Terminator::Return(Some(gpr_acc)),
            }],
            resolved_unrolls: Vec::new(),
        };

        let res = allocate(&kernel);
        assert!(res.max_live_gpr >= 15);
        assert!(res.max_live_vec >= 10);
        // All 5 callee-saved GPRs must be used before spilling.
        assert_eq!(
            res.callee_saved_used,
            vec![Gpr::Rbx, Gpr::R12, Gpr::R13, Gpr::R14, Gpr::R15]
        );
        assert!(res.gpr_spills >= 2);
        assert_eq!(res.vec_spills, 0);
        assert!(res.stack_frame_size > 0);
        assert_eq!(res.stack_frame_size % 16, 0);
        assert_eq!(res.budget_violations.len(), 2);
        assert!(res.budget_violations[0].contains("max_live_gpr"));
        assert!(res.budget_violations[1].contains("max_live_vec"));
    }
}
