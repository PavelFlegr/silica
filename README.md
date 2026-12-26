# Silica

**A microarchitecture-explicit CPU language that compiles directly to x86-64 (scalar + AVX2/FMA) so LLMs can optimize hardware directly—no LLVM, zero external crate dependencies.**

Silica sits between C/Rust (which hide cache lines, OoO ports, speculation vs. predication, and register pressure behind `-O3` heuristics) and raw assembly (which is noisy and brittle for LLM edits):

- **Direct x86-64 + VEX (AVX2/FMA) backend:** 1:1 deterministic lowering from typed SSA IR to machine code in **~7–27 µs**, with both an in-memory `mmap` JIT and a relocatable System V AMD64 **ELF64 `.o`** writer (links cleanly with `gcc`/`clang`).
- **Explicit CPU execution model:**
  - `branch(cond, prob=0.95)` vs. guaranteed-branchless `select(...)` (`cmovcc`) and `vselect8(...)` (`vblendvps`).
  - Explicit ILP accumulator chains (`var acc[8]: vec8f = zero8()`) and compile-time `unroll k in 0..8`.
  - Explicit cache & memory control: `ro`/`rw` `ptr<f32, align=64>` `disjoint(...)`, `prefetch_l1`/`l2`/`nta`, and non-temporal `store8_stream` (`vmovntps`).
  - Explicit 32-byte/64-byte loop header alignment (`align=32`) for Zen 3's Op Cache (DSB).
  - Explicit register pressure budgets (`@max_live_vec(14)`, `@max_live_gpr(10)`) enforced by a transparent linear-scan allocator with zero-hidden-spill telemetry.
- **Built-in LLM feedback loop:** Every compile emits structured JSON combining register-allocator spill/live-set counts, a **Zen 3 static port/latency analyzer** (ALU, Load/Store/AGU, FP FMA, FP Add, loop-carried critical-path cycles, actionable recommendations), and live Linux **`perf_event_open`** hardware counters (cycles, instructions, IPC, branch misses, L1d read misses).

---

## Example Kernel

```silica
@target(zen3)
@max_live_vec(14)
@max_live_gpr(10)
kernel dot_filtered_opt(
    a: ro ptr<f32, align=64>,
    b: ro ptr<f32, align=64>,
    n: i64,
    thresh: f32,
) -> f32 {
    let v_thresh = splat8(thresh);
    let v_zero = zero8();
    var acc[4]: vec8f = zero8();

    loop i in 0..n step 32 align=32 {
        prefetch_l1(a, i + 64);
        prefetch_l1(b, i + 64);

        unroll k in 0..4 {
            let va = load8_aligned(a, i + k * 8);
            let vb = load8_aligned(b, i + k * 8);
            let m = vcmpgt8(va, v_thresh);
            let masked_a = vselect8(m, va, v_zero);
            acc[k] = fma(masked_a, vb, acc[k]);
        }
    }

    let s01 = acc[0] + acc[1];
    let s23 = acc[2] + acc[3];
    return vreduce_add8(s01 + s23);
}
```

---

## Controlled LLM A/B Experiment (C vs. Silica)

Tested on **AMD Ryzen 7 5800X (Zen 3, AVX2 + FMA, Linux)** using the exact same LLM (`Gemini Neon`), 4 optimization iterations per kernel (12 total per arm), and identical spec-verification + `perf_event_open` hardware counters:

- **Arm A (C):** `gcc -O3 -march=native -ffast-math` with `<immintrin.h>` allowed, `perf_event_open` JSON ([ab_test/c_log.jsonl](ab_test/c_log.jsonl))
- **Arm B (Silica):** `silica` direct x86-64 JIT + Zen 3 static port/latency JSON + `perf_event_open` JSON ([ab_test/silica_log.jsonl](ab_test/silica_log.jsonl))

| Metric | Arm A: C (`gcc -O3 -ffast-math` + AVX2) | Arm B: Silica (Direct x86-64) |
| :--- | ---: | ---: |
| **Compile success / Verified** | 12/12 / 12/12 | 12/12 / 12/12 |
| **Total compile time (12 iters)** | 3,774.66 ms (~315 ms/iter) | **0.24 ms** (~20 µs/iter — **15,533× faster**) |
| **`dot_filtered` (loop best / H2H re-run)** | 0.3190 / 0.3595 cyc/elem | **0.3162 / 0.3025 cyc/elem** (3.05 IPC) |
| **`saxpy_stream` (loop best / H2H re-run)** | 1.5123 / **1.3874** cyc/elem | **1.3949** / 1.5403 cyc/elem (DRAM-bound) |
| **`clamp_weighted_sum` (loop best / H2H re-run)** | 0.3110 / 0.3063 cyc/elem | **0.3009 / 0.3031 cyc/elem** (3.48 IPC) |

Notable emergent behavior: on `clamp_weighted_sum`, Silica's static Zen 3 analyzer flagged `FP_ADD_PORT_BOUND` (6.0 cyc on FP2/3 vs. 2.0 cyc on FP0/1). The LLM responded by replacing `acc[k] + clamped` with `fma(clamped, splat8(1.0), acc[k])` (`vfmadd231ps` on FP0/1), balancing Zen 3's FP pipes evenly and outperforming both `gcc -O3 -ffast-math` and hand-tuned C AVX2 intrinsics.

---

## Architecture

```text
src/
├── ir.rs        # Typed SSA IR with explicit hardware contracts
├── parser.rs    # Lexer, recursive-descent parser, unroll & SIB folding, ro/rw checks
├── x86_enc.rs   # Zero-dependency x86-64 + VEX (AVX2/FMA) byte emitter & NOP alignment
├── regalloc.rs  # Transparent linear-scan allocator (GPR + YMM) with spill/budget telemetry
├── codegen.rs   # 1:1 lowering, System V ABI, mmap RW->RX JIT, relocatable ELF64 .o writer
├── uarch.rs     # Zen 3 static port/latency model, Linux perf_event_open, JSON diagnostics
└── main.rs      # CLI: compile, emit-obj, bench, eval-slc, eval-c
```

## Quick Start

Requires Linux x86-64 with AVX2 + FMA and Rust (`cargo`).

```bash
cargo test
cargo build --release

# Run built-in verification + GCC/Clang benchmark + ELF64 .o link test
./target/release/silica bench

# Compile a kernel and inspect JSON Zen 3 static diagnostics
./target/release/silica compile examples/dot_filtered_opt.slc

# Emit a linkable System V AMD64 ELF64 object file
./target/release/silica emit-obj examples/dot_filtered_opt.slc -o /tmp/dot_opt.o
```

## License

MIT
