# Silica

**A microarchitecture-explicit CPU language that compiles directly to x86-64 (scalar + AVX2/FMA) so LLMs can optimize hardware directly—no LLVM, zero external crate dependencies.**

Silica sits between C/Rust (which hide cache lines, OoO ports, speculation vs. predication, and register pressure behind `-O3` heuristics) and raw assembly (which is noisy and brittle for LLM edits):

- **Direct x86-64 + VEX (AVX2/FMA/F16C/BMI1) backend:** 1:1 deterministic lowering from typed SSA IR to machine code in **~7–27 µs**, with an in-memory `mmap` JIT, relocatable System V AMD64 **ELF64 `.o`** writer, and automatic C/Rust FFI header generation (`--emit-header`, `--emit-rs`).
- **Explicit CPU execution model:**
  - `branch(cond, prob=0.95)` vs. guaranteed-branchless `select(...)` (`cmovcc`) and `vselect8(...)` (`vblendvps`).
  - Explicit ILP accumulator chains (`var acc[8]: vec8f = zero8()`) and compile-time `unroll k in 0..8`.
  - Arbitrary-length loops via bitwise/BMI1 ops (`&`, `|`, `^`, `<<`, `>>`, `sar`, `popcnt`, `tzcnt`) for clean vectorized main + scalar tail loops (`n & -32`).
  - Real-world SIMD types: `vec8f`, `vec8i32`, `mask8`, F16C widening loads (`load8_f16` → `vcvtph2ps`), `u8` widening loads (`load8_u8` → `vpmovzxbd`), `vsqrt8`, `vrsqrt8`, `vperm8`.
  - Explicit cache & memory control: `ro`/`rw` `ptr<T, align=64>` `disjoint(...)`, `prefetch_l1`/`l2`/`nta`, non-temporal `store8_stream` (`vmovntps`), and explicit `sfence()` (with static warning if omitted).
  - Explicit 32-byte/64-byte loop header alignment (`align=32`) for Zen 3's Op Cache (DSB).
  - Explicit register pressure budgets (`@max_live_vec(14)`, `@max_live_gpr(10)`) enforced by a transparent linear-scan allocator with zero-hidden-spill telemetry.
- **Built-in verification & LLM feedback loop:**
  - In-file `spec` blocks verified against JIT machine code via a reference IR interpreter across edge lengths `[0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 129]` + `objdump` disassembly oracle (`silica verify`).
  - Randomized differential fuzzer (200+ spill-heavy kernels) + System V AMD64 callee-saved register & 16B stack alignment sentinel (`silica fuzz`).
  - Structured JSON combining register-allocator telemetry, a **Zen 3 static port/latency analyzer**, and live Linux **`perf_event_open`** hardware counters.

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
├── ir.rs        # Typed SSA IR with explicit hardware contracts & in-file spec support
├── parser.rs    # Lexer, recursive-descent parser, unroll & SIB folding, ro/rw checks
├── x86_enc.rs   # Zero-dependency x86-64 + VEX (AVX2/FMA/F16C/BMI1) emitter & NOP alignment
├── regalloc.rs  # Transparent linear-scan allocator (GPR + YMM) with spill/budget telemetry
├── codegen.rs   # 1:1 lowering, System V ABI, mmap JIT, ELF64 .o writer, C/Rust FFI headers
├── eval.rs      # Reference IR interpreter, objdump disassembly oracle, spec verifier
├── fuzz.rs      # Randomized differential fuzzer & ABI callee-saved register sentinel
├── uarch.rs     # Zen 3 static port/latency model, Linux perf_event_open, JSON diagnostics
└── main.rs      # CLI: compile, emit-obj, verify, fuzz, bench, eval-slc, eval-c
```

## Quick Start

Requires Linux x86-64 with AVX2 + FMA + F16C and Rust (`cargo`).

```bash
cargo test
cargo build --release

# Verify in-file spec equivalence across edge lengths + objdump decode check
./target/release/silica verify examples/dot_f16_spec.slc
./target/release/silica verify examples/u8_weighted_sum_spec.slc

# Run randomized differential fuzzer + System V ABI callee-saved sentinel
./target/release/silica fuzz --cases 200

# Emit a linkable ELF64 .o + drop-in C & Rust FFI headers
./target/release/silica emit-obj examples/dot_f16_spec.slc \
  -o /tmp/dot_f16.o --emit-header /tmp/dot_f16.h --emit-rs /tmp/dot_f16.rs

# Run built-in verification + GCC/Clang benchmark + ELF64 .o link test
./target/release/silica bench

# Compile a kernel and inspect JSON Zen 3 static diagnostics
./target/release/silica compile examples/dot_filtered_opt.slc
```

## License

MIT
