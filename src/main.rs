mod ir;
mod parser;
mod x86_enc;
mod regalloc;
mod uarch;
mod codegen;
mod eval;
mod fuzz;

use std::alloc::{alloc, dealloc, Layout};
use std::env;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{self, Command};
use std::ptr::NonNull;
use std::slice;
use std::time::Instant;

use crate::codegen::{
    compile_kernel, emit_c_header, emit_rust_ffi, write_elf64_object, CompiledKernel, JitKernel,
};
use crate::ir::Kernel;
use crate::parser::parse_module;
use crate::uarch::{analyze_zen3, DiagnosticsReport, PerfReport, PerfSession, RegAllocSummary};

// ============================================================================
// Entry Point & CLI Dispatch
// ============================================================================

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(|s| s.as_str()) {
        None | Some("bench") => run_bench(),
        Some("compile") => cmd_compile(&args[1..]),
        Some("emit-obj") => cmd_emit_obj(&args[1..]),
        Some("verify") => cmd_verify(&args[1..]),
        Some("fuzz") => cmd_fuzz(&args[1..]),
        Some("eval-slc") => cmd_eval_slc(&args[1..]),
        Some("eval-c") => cmd_eval_c(&args[1..]),
        Some("-h" | "--help" | "help") => {
            print_usage();
            Ok(())
        }
        Some(other) => Err(format!("unknown subcommand '{other}'\n\n{}", usage_text())),
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        process::exit(1);
    }
}

fn usage_text() -> &'static str {
    "Usage:
  silica bench                                                                                  Run verification, hardware benchmarks, and ELF .o link test (default)
  silica compile <file.slc>                                                                     Compile kernel(s) and print Zen 3 JSON diagnostics
  silica emit-obj <file.slc> -o <out.o> [--emit-header <out.h>] [--emit-rs <out.rs>]            Emit a linkable ELF64 object (.o) and optional C/Rust FFI headers
  silica verify <file.slc>                                                                      Verify kernel disassembly and check kernels against in-file specs
  silica fuzz [--cases N]                                                                       Run differential fuzzer (default N=100) and ABI callee-saved check
  silica eval-slc <kernel_id> <file.slc> --log <path.jsonl> --iter <n>                          Evaluate a Silica kernel and append JSONL telemetry
  silica eval-c <kernel_id> <file.c> --log <path.jsonl> --iter <n>                              Compile with GCC -O3, evaluate a C kernel, and append JSONL telemetry"
}

fn print_usage() {
    println!("{}", usage_text());
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or_else(|| "expected <file.slc> after 'compile'".to_string())?;
    let src = fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    let module = parse_module(&src)?;
    if module.kernels.is_empty() {
        return Err(format!("no kernels found in '{path}'"));
    }

    for (idx, kernel) in module.kernels.iter().enumerate() {
        let compiled = compile_kernel(kernel)?;
        let report = build_diagnostics(kernel, &compiled, None, None);
        if idx > 0 {
            println!();
        }
        println!("{}", report.to_json());
    }
    Ok(())
}

fn cmd_emit_obj(args: &[String]) -> Result<(), String> {
    let usage =
        "usage: silica emit-obj <file.slc> -o <out.o> [--emit-header <out.h>] [--emit-rs <out.rs>]";
    let src_path = args.first().ok_or_else(|| usage.to_string())?;
    let mut out_path: Option<&str> = None;
    let mut header_path: Option<&str> = None;
    let mut rs_path: Option<&str> = None;

    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "-o" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| format!("missing value for -o\n{usage}"))?;
                out_path = Some(val.as_str());
            }
            "--emit-header" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| format!("missing value for --emit-header\n{usage}"))?;
                header_path = Some(val.as_str());
            }
            "--emit-rs" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| format!("missing value for --emit-rs\n{usage}"))?;
                rs_path = Some(val.as_str());
            }
            other => {
                return Err(format!("unexpected argument '{other}'\n{usage}"));
            }
        }
        idx += 1;
    }

    let out_path = out_path.ok_or_else(|| format!("missing required -o <out.o>\n{usage}"))?;

    let src =
        fs::read_to_string(src_path).map_err(|e| format!("failed to read '{src_path}': {e}"))?;
    let module = parse_module(&src)?;
    let kernel = module
        .kernels
        .first()
        .ok_or_else(|| format!("no kernels found in '{src_path}'"))?;
    let compiled = compile_kernel(kernel)?;
    write_elf64_object(Path::new(out_path), &compiled)?;

    println!(
        "emitted '{}' -> {} ({} bytes, compiled in {} us)",
        compiled.name,
        out_path,
        compiled.machine_code.len(),
        compiled.compile_time_us
    );

    if let Some(h_path) = header_path {
        let header = emit_c_header(kernel);
        fs::write(h_path, header)
            .map_err(|e| format!("failed to write C header '{h_path}': {e}"))?;
        println!("emitted C header '{}' -> {}", compiled.name, h_path);
    }

    if let Some(r_path) = rs_path {
        let rs_ffi = emit_rust_ffi(kernel);
        fs::write(r_path, rs_ffi)
            .map_err(|e| format!("failed to write Rust FFI '{r_path}': {e}"))?;
        println!("emitted Rust FFI '{}' -> {}", compiled.name, r_path);
    }

    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let path = args
        .first()
        .ok_or_else(|| "usage: silica verify <file.slc>".to_string())?;
    let src = fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
    let module = parse_module(&src)?;
    if module.kernels.is_empty() {
        return Err(format!("no kernels found in '{path}'"));
    }

    let mut failures = 0usize;
    let mut verified_specs = 0usize;

    for kernel in &module.kernels {
        let compiled = compile_kernel(kernel)?;
        let disasm_res = eval::verify_disassembly(&compiled.machine_code);
        let disasm_summary = match &disasm_res {
            Ok(insn_count) => format!("PASS ({insn_count} insns, {} bytes)", compiled.machine_code.len()),
            Err(err) => {
                failures += 1;
                format!("FAIL ({err})")
            }
        };

        let spec_summary = match module.specs.iter().find(|s| s.name == kernel.name) {
            Some(spec) => match eval::verify_kernel_against_spec(spec, &compiled, kernel) {
                Ok(report) => {
                    verified_specs += 1;
                    format!("PASS ({report:?})")
                }
                Err(err) => {
                    failures += 1;
                    format!("FAIL ({err})")
                }
            },
            None => "SKIP (no matching spec)".to_string(),
        };

        println!(
            "verify '{}': disasm={} | spec={}",
            kernel.name, disasm_summary, spec_summary
        );
    }

    println!(
        "summary: {} kernel(s) checked, {} spec-verified, {} failure(s)",
        module.kernels.len(),
        verified_specs,
        failures
    );

    if failures > 0 {
        Err(format!("{failures} verification check(s) failed for '{path}'"))
    } else {
        Ok(())
    }
}

fn cmd_fuzz(args: &[String]) -> Result<(), String> {
    let usage = "usage: silica fuzz [--cases N]";
    let mut num_cases: usize = 100;

    let mut idx = 0;
    while idx < args.len() {
        match args[idx].as_str() {
            "--cases" => {
                idx += 1;
                let val = args
                    .get(idx)
                    .ok_or_else(|| format!("missing value for --cases\n{usage}"))?;
                num_cases = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --cases value '{val}' (expected non-negative integer)"))?;
            }
            other => {
                return Err(format!("unexpected argument '{other}'\n{usage}"));
            }
        }
        idx += 1;
    }

    const FUZZ_SEED: u64 = 0x5111_CA02;
    let fuzz_res = fuzz::run_differential_fuzz(num_cases, FUZZ_SEED);
    let abi_res = fuzz::verify_abi_callee_saved();

    match &fuzz_res {
        Ok(report) => println!("differential fuzz (cases={num_cases}, seed=0x{FUZZ_SEED:08X}): PASS ({report:?})"),
        Err(err) => println!("differential fuzz (cases={num_cases}, seed=0x{FUZZ_SEED:08X}): FAIL ({err})"),
    }

    match &abi_res {
        Ok(()) => println!("ABI callee-saved sentinel: PASS"),
        Err(err) => println!("ABI callee-saved sentinel: FAIL ({err})"),
    }

    if let Err(err) = fuzz_res {
        return Err(format!("differential fuzz failed: {err}"));
    }
    if let Err(err) = abi_res {
        return Err(format!("ABI callee-saved check failed: {err}"));
    }

    Ok(())
}

fn build_diagnostics(
    kernel: &Kernel,
    compiled: &CompiledKernel,
    dynamic_perf: Option<PerfReport>,
    verified: Option<bool>,
) -> DiagnosticsReport {
    let ra = &compiled.regalloc;
    let static_zen3 = analyze_zen3(
        kernel,
        ra.max_live_gpr,
        ra.max_live_vec,
        ra.gpr_spills,
        ra.vec_spills,
        &ra.budget_violations,
        compiled.machine_code.len(),
        compiled.loop_aligned_32,
    );

    DiagnosticsReport {
        kernel_name: compiled.name.clone(),
        target: kernel.target.clone(),
        compile_time_us: compiled.compile_time_us,
        code_size_bytes: compiled.machine_code.len(),
        regalloc: RegAllocSummary {
            max_live_gpr: ra.max_live_gpr,
            max_live_vec: ra.max_live_vec,
            gpr_spills: ra.gpr_spills,
            vec_spills: ra.vec_spills,
            budget_violations: ra.budget_violations.clone(),
        },
        static_zen3,
        dynamic_perf,
        verified,
        resolved_unrolls: kernel.resolved_unrolls.clone(),
    }
}

// ============================================================================
// 64-Byte Aligned Buffer & Deterministic PRNG
// ============================================================================

/// Contiguous `f32` buffer guaranteed to be 64-byte aligned (cache-line & AVX2
/// `vmovaps` / `vmovntps` safe).
struct AlignedBuffer {
    ptr: NonNull<f32>,
    len: usize,
    layout: Layout,
}

impl AlignedBuffer {
    fn new_zeroed(len: usize) -> Self {
        assert!(len > 0, "AlignedBuffer length must be > 0");
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .expect("buffer size overflow");
        let layout = Layout::from_size_align(bytes, 64).expect("valid 64-byte aligned layout");
        // SAFETY: `bytes > 0` and alignment is a power of two (64).
        let raw = unsafe { alloc(layout) };
        let ptr = NonNull::new(raw as *mut f32).expect("aligned allocation failed");
        let mut buf = Self { ptr, len, layout };
        buf.as_mut_slice().fill(0.0);
        buf
    }

    fn as_slice(&self) -> &[f32] {
        // SAFETY: `ptr` is valid for `len` initialized `f32` elements for `&self`'s lifetime.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: `ptr` is uniquely owned and valid for `len` initialized `f32` elements.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    fn as_ptr(&self) -> *const f32 {
        self.ptr.as_ptr()
    }

    fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr.as_ptr()
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` via `std::alloc::alloc`.
        unsafe {
            dealloc(self.ptr.as_ptr() as *mut u8, self.layout);
        }
    }
}

/// Deterministic xorshift64* PRNG producing floats uniformly in `[-1.0, 1.0]`.
fn fill_random_unit(buf: &mut [f32], seed: u64) {
    let mut state = seed | 1;
    for slot in buf.iter_mut() {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        // Map top 24 bits to [0.0, 1.0), then scale to [-1.0, 1.0).
        let unit = ((bits >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
        *slot = unit * 2.0 - 1.0;
    }
}

// ============================================================================
// Dynamic Library Loader (Zero External Dependencies)
// ============================================================================

const RTLD_NOW: c_int = 2;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

struct DynLib {
    handle: *mut c_void,
}

impl DynLib {
    fn open(path: &Path) -> Result<Self, String> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|e| format!("invalid library path: {e}"))?;
        // SAFETY: `c_path` is a valid NUL-terminated string.
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            return Err(format!("dlopen failed for '{}'", path.display()));
        }
        Ok(Self { handle })
    }

    fn symbol(&self, name: &str) -> Result<*const u8, String> {
        let c_name = CString::new(name).map_err(|e| format!("invalid symbol name: {e}"))?;
        // SAFETY: `self.handle` is an open dlopen handle and `c_name` is NUL-terminated.
        let ptr = unsafe { dlsym(self.handle, c_name.as_ptr()) };
        if ptr.is_null() {
            return Err(format!("dlsym failed for symbol '{name}'"));
        }
        Ok(ptr as *const u8)
    }
}

impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `dlopen` and is closed once.
            unsafe {
                dlclose(self.handle);
            }
        }
    }
}

// ============================================================================
// Reference Specifications & C Compiler Harness
// ============================================================================

type DotFn = unsafe extern "C" fn(*const f32, *const f32, i64, f32) -> f32;
type SaxpyFn = unsafe extern "C" fn(*const f32, *const f32, *mut f32, i64, f32);
type ClampSumFn = unsafe extern "C" fn(*const f32, *const f32, i64, f32, f32) -> f32;

fn spec_dot_filtered(a: &[f32], b: &[f32], thresh: f32) -> f32 {
    let mut sum = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        if va > thresh {
            sum += (va as f64) * (vb as f64);
        }
    }
    sum as f32
}

fn spec_saxpy(a: &[f32], b: &[f32], alpha: f32, out: &mut [f32]) {
    for ((&va, &vb), dst) in a.iter().zip(b.iter()).zip(out.iter_mut()) {
        *dst = alpha * va + vb;
    }
}

fn spec_clamp_weighted_sum(a: &[f32], b: &[f32], lo: f32, hi: f32) -> f32 {
    let mut sum = 0.0f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let clamped = (va * vb).clamp(lo, hi);
        sum += clamped as f64;
    }
    sum as f32
}

fn verify_scalar(got: f32, expected: f32) -> bool {
    if !got.is_finite() {
        return false;
    }
    let denom = expected.abs().max(1.0);
    (got - expected).abs() / denom < 1e-4
}

fn verify_slice(got: &[f32], expected: &[f32]) -> bool {
    if got.len() != expected.len() {
        return false;
    }
    for (&g, &e) in got.iter().zip(expected.iter()) {
        if !verify_scalar(g, e) {
            return false;
        }
    }
    true
}

fn verify_slice_max_abs(got: &[f32], expected: &[f32], tol: f32) -> bool {
    if got.len() != expected.len() {
        return false;
    }
    for (&g, &e) in got.iter().zip(expected.iter()) {
        if !g.is_finite() || (g - e).abs() >= tol {
            return false;
        }
    }
    true
}

struct CompiledCLib {
    compiler_label: String,
    compile_time_us: u64,
    _lib: DynLib,
    dot_fn: DotFn,
    saxpy_fn: SaxpyFn,
}

const C_BENCH_SRC: &str = r#"
#include <stdint.h>

float dot_filtered_c(const float *restrict a, const float *restrict b, int64_t n, float thresh) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > thresh) {
            acc += a[i] * b[i];
        }
    }
    return acc;
}

void saxpy_c(const float *restrict a, const float *restrict b, float *restrict out, int64_t n, float alpha) {
    for (int64_t i = 0; i < n; i++) {
        out[i] = alpha * a[i] + b[i];
    }
}
"#;

fn compile_c_reference(compiler: &str, label: &str, out_so: &Path) -> Option<CompiledCLib> {
    let src_path = Path::new("/tmp/silica_bench_ref.c");
    let start = Instant::now();
    let status = Command::new(compiler)
        .args([
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            src_path.to_str()?,
            "-o",
            out_so.to_str()?,
        ])
        .status()
        .ok()?;
    let compile_time_us = start.elapsed().as_micros() as u64;

    if !status.success() {
        return None;
    }

    let lib = DynLib::open(out_so).ok()?;
    let dot_ptr = lib.symbol("dot_filtered_c").ok()?;
    let saxpy_ptr = lib.symbol("saxpy_c").ok()?;

    // SAFETY: Symbols match the exact C function signatures in `C_BENCH_SRC`.
    let dot_fn: DotFn = unsafe { std::mem::transmute(dot_ptr) };
    let saxpy_fn: SaxpyFn = unsafe { std::mem::transmute(saxpy_ptr) };

    Some(CompiledCLib {
        compiler_label: label.to_string(),
        compile_time_us,
        _lib: lib,
        dot_fn,
        saxpy_fn,
    })
}

// ============================================================================
// Benchmark Suite & ELF64 Link Verification
// ============================================================================

struct BenchRow {
    label: String,
    compile_us: u64,
    report: PerfReport,
    verified: bool,
    group: &'static str,
}

fn resolve_example_path(filename: &str) -> Result<PathBuf, String> {
    let local = PathBuf::from("examples").join(filename);
    if local.exists() {
        return Ok(local);
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("examples")
        .join(filename);
    if manifest.exists() {
        return Ok(manifest);
    }
    Err(format!(
        "could not locate example kernel '{filename}' (checked {} and {})",
        local.display(),
        manifest.display()
    ))
}

fn load_and_compile_example(filename: &str) -> Result<(Kernel, CompiledKernel, JitKernel), String> {
    let path = resolve_example_path(filename)?;
    let src = fs::read_to_string(&path)
        .map_err(|e| format!("failed to read '{}': {e}", path.display()))?;
    let module = parse_module(&src)?;
    let kernel = module
        .kernels
        .into_iter()
        .next()
        .ok_or_else(|| format!("no kernel found in '{}'", path.display()))?;
    let compiled = compile_kernel(&kernel)?;
    let jit = JitKernel::from_compiled(&compiled)?;
    Ok((kernel, compiled, jit))
}

fn run_bench() -> Result<(), String> {
    const DOT_N: usize = 1_048_576; // 4 MiB per array (> L2, fits in L3), multiple of 32
    const SAXPY_N: usize = 4_194_304; // 16 MiB per array (streaming working set), multiple of 32
    const DOT_ITERS: usize = 30;
    const SAXPY_ITERS: usize = 15;
    const THRESH: f32 = 0.0;
    const ALPHA: f32 = 2.5;

    println!("=== Silica v0.1 Verification & Hardware Benchmark Suite ===");
    println!(
        "dot_filtered: N = {} ({:.1} MiB/array, thresh = {:.1}, ~50% unpredictable)",
        DOT_N,
        (DOT_N * 4) as f64 / (1024.0 * 1024.0),
        THRESH
    );
    println!(
        "saxpy_stream: N = {} ({:.1} MiB/array, alpha = {:.1}, 64B aligned)",
        SAXPY_N,
        (SAXPY_N * 4) as f64 / (1024.0 * 1024.0),
        ALPHA
    );
    println!();

    // 1. Allocate 64-byte aligned buffers and populate deterministic pseudo-random data.
    let mut dot_a = AlignedBuffer::new_zeroed(DOT_N);
    let mut dot_b = AlignedBuffer::new_zeroed(DOT_N);
    fill_random_unit(dot_a.as_mut_slice(), 0x51C1_CA01_DEAD_BEEF);
    fill_random_unit(dot_b.as_mut_slice(), 0x51C1_CA02_CAFE_BABE);
    let expected_dot = spec_dot_filtered(dot_a.as_slice(), dot_b.as_slice(), THRESH);

    let mut saxpy_a = AlignedBuffer::new_zeroed(SAXPY_N);
    let mut saxpy_b = AlignedBuffer::new_zeroed(SAXPY_N);
    let mut saxpy_out = AlignedBuffer::new_zeroed(SAXPY_N);
    let mut saxpy_expected = AlignedBuffer::new_zeroed(SAXPY_N);
    fill_random_unit(saxpy_a.as_mut_slice(), 0x51C1_CA03_1234_5678);
    fill_random_unit(saxpy_b.as_mut_slice(), 0x51C1_CA04_9ABC_DEF0);
    spec_saxpy(
        saxpy_a.as_slice(),
        saxpy_b.as_slice(),
        ALPHA,
        saxpy_expected.as_mut_slice(),
    );

    // 2. Compile Silica example kernels to JIT machine code.
    let (naive_ir, naive_compiled, naive_jit) = load_and_compile_example("dot_filtered_naive.slc")?;
    let (opt_ir, opt_compiled, opt_jit) = load_and_compile_example("dot_filtered_opt.slc")?;
    let (_saxpy_ir, saxpy_compiled, saxpy_jit) = load_and_compile_example("saxpy_stream.slc")?;

    // SAFETY: Silica kernels match System V AMD64 calling conventions for their signatures.
    let naive_fn: DotFn = unsafe { std::mem::transmute(naive_jit.as_ptr()) };
    let opt_fn: DotFn = unsafe { std::mem::transmute(opt_jit.as_ptr()) };
    let saxpy_fn: SaxpyFn = unsafe { std::mem::transmute(saxpy_jit.as_ptr()) };

    // 3. Compile reference C kernels with GCC and Clang (if available on PATH).
    fs::write("/tmp/silica_bench_ref.c", C_BENCH_SRC)
        .map_err(|e| format!("failed to write /tmp/silica_bench_ref.c: {e}"))?;
    let gcc_lib = compile_c_reference("gcc", "GCC -O3", Path::new("/tmp/silica_bench_gcc.so"));
    let clang_lib =
        compile_c_reference("clang", "Clang -O3", Path::new("/tmp/silica_bench_clang.so"));

    // 4. Benchmark and verify every implementation using the same PerfSession harness.
    let mut rows: Vec<BenchRow> = Vec::new();

    // --- dot_filtered benchmarks ---
    let mut bench_dot = |label: String, compile_us: u64, func: DotFn| -> (PerfReport, bool) {
        // Warmup + correctness check
        let got = unsafe { func(dot_a.as_ptr(), dot_b.as_ptr(), DOT_N as i64, THRESH) };
        let ok = verify_scalar(got, expected_dot);
        for _ in 0..2 {
            black_box(unsafe { func(dot_a.as_ptr(), dot_b.as_ptr(), DOT_N as i64, THRESH) });
        }
        let report = PerfSession::measure(DOT_ITERS, DOT_N, || {
            let v = unsafe { func(dot_a.as_ptr(), dot_b.as_ptr(), DOT_N as i64, THRESH) };
            black_box(v);
        });
        rows.push(BenchRow {
            label,
            compile_us,
            report: report.clone(),
            verified: ok,
            group: "dot",
        });
        (report, ok)
    };

    let (naive_perf, naive_ok) = bench_dot(
        "Silica dot_naive".to_string(),
        naive_compiled.compile_time_us,
        naive_fn,
    );
    let (opt_perf, opt_ok) = bench_dot(
        "Silica dot_opt".to_string(),
        opt_compiled.compile_time_us,
        opt_fn,
    );

    let mut gcc_dot_ns: Option<f64> = None;
    if let Some(ref gcc) = gcc_lib {
        let (rep, _) = bench_dot(
            format!("{} dot_c", gcc.compiler_label),
            gcc.compile_time_us,
            gcc.dot_fn,
        );
        gcc_dot_ns = Some(rep.ns_per_elem);
    }
    if let Some(ref clang) = clang_lib {
        let _ = bench_dot(
            format!("{} dot_c", clang.compiler_label),
            clang.compile_time_us,
            clang.dot_fn,
        );
    }

    // --- saxpy benchmarks ---
    let mut bench_saxpy = |label: String, compile_us: u64, func: SaxpyFn| -> PerfReport {
        saxpy_out.as_mut_slice().fill(0.0);
        unsafe {
            func(
                saxpy_a.as_ptr(),
                saxpy_b.as_ptr(),
                saxpy_out.as_mut_ptr(),
                SAXPY_N as i64,
                ALPHA,
            );
        }
        let ok = verify_slice(saxpy_out.as_slice(), saxpy_expected.as_slice());
        for _ in 0..2 {
            unsafe {
                func(
                    saxpy_a.as_ptr(),
                    saxpy_b.as_ptr(),
                    saxpy_out.as_mut_ptr(),
                    SAXPY_N as i64,
                    ALPHA,
                );
            }
            black_box(saxpy_out.as_slice()[0]);
        }
        let report = PerfSession::measure(SAXPY_ITERS, SAXPY_N, || {
            unsafe {
                func(
                    saxpy_a.as_ptr(),
                    saxpy_b.as_ptr(),
                    saxpy_out.as_mut_ptr(),
                    SAXPY_N as i64,
                    ALPHA,
                );
            }
            black_box(saxpy_out.as_slice()[0]);
        });
        rows.push(BenchRow {
            label,
            compile_us,
            report: report.clone(),
            verified: ok,
            group: "saxpy",
        });
        report
    };

    let _ = bench_saxpy(
        "Silica saxpy_stream".to_string(),
        saxpy_compiled.compile_time_us,
        saxpy_fn,
    );

    let mut gcc_saxpy_ns: Option<f64> = None;
    if let Some(ref gcc) = gcc_lib {
        let rep = bench_saxpy(
            format!("{} saxpy_c", gcc.compiler_label),
            gcc.compile_time_us,
            gcc.saxpy_fn,
        );
        gcc_saxpy_ns = Some(rep.ns_per_elem);
    }
    if let Some(ref clang) = clang_lib {
        let _ = bench_saxpy(
            format!("{} saxpy_c", clang.compiler_label),
            clang.compile_time_us,
            clang.saxpy_fn,
        );
    }

    // 5. Print benchmark comparison table.
    print_bench_table(&rows, gcc_dot_ns, gcc_saxpy_ns);

    // 6. Print structured LLM JSON diagnostics for naive vs optimized dot_filtered.
    let naive_diag = build_diagnostics(&naive_ir, &naive_compiled, Some(naive_perf), Some(naive_ok));
    let opt_diag = build_diagnostics(&opt_ir, &opt_compiled, Some(opt_perf), Some(opt_ok));

    println!("\n=== Structured Diagnostics: dot_filtered_naive ===");
    println!("{}", naive_diag.to_json());
    println!("\n=== Structured Diagnostics: dot_filtered_opt ===");
    println!("{}", opt_diag.to_json());

    // 7. Test ELF64 .o emission + linking with a standalone C driver.
    println!("\n=== ELF64 Relocatable Object (.o) Link Test ===");
    match test_elf64_link(&opt_compiled) {
        Ok(msg) => println!("ELF64 link & run: PASS ({msg})"),
        Err(err) => println!("ELF64 link & run: FAIL ({err})"),
    }

    Ok(())
}

fn fmt_opt(val: Option<f64>, decimals: usize) -> String {
    match val {
        Some(v) => format!("{v:.decimals$}"),
        None => "n/a".to_string(),
    }
}

fn fmt_pct(val: Option<f64>) -> String {
    match val {
        Some(v) => format!("{:.2}%", v * 100.0),
        None => "n/a".to_string(),
    }
}

fn print_bench_table(rows: &[BenchRow], gcc_dot_ns: Option<f64>, gcc_saxpy_ns: Option<f64>) {
    println!(
        "{:<22} {:>11} {:>9} {:>6} {:>9} {:>9} {:>8} {:>9} {:>8}",
        "Kernel",
        "Compile(us)",
        "Cyc/elem",
        "IPC",
        "BrMiss%",
        "L1dM/1k",
        "ns/elem",
        "vs GCC",
        "Verified"
    );
    println!("{}", "-".repeat(100));

    let mut last_group = "";
    for row in rows {
        if !last_group.is_empty() && row.group != last_group {
            println!("{}", "-".repeat(100));
        }
        last_group = row.group;

        let baseline_ns = match row.group {
            "dot" => gcc_dot_ns,
            "saxpy" => gcc_saxpy_ns,
            _ => None,
        };
        let speedup = match baseline_ns {
            Some(base) if row.report.ns_per_elem > 0.0 => {
                format!("{:.2}x", base / row.report.ns_per_elem)
            }
            _ => "n/a".to_string(),
        };

        println!(
            "{:<22} {:>11} {:>9} {:>6} {:>9} {:>9} {:>8.3} {:>9} {:>8}",
            row.label,
            row.compile_us,
            fmt_opt(row.report.cycles_per_elem, 3),
            fmt_opt(row.report.ipc, 2),
            fmt_pct(row.report.branch_miss_rate),
            fmt_opt(row.report.l1d_misses_per_1k_elems, 2),
            row.report.ns_per_elem,
            speedup,
            if row.verified { "PASS" } else { "FAIL" }
        );
    }
}

fn test_elf64_link(compiled: &CompiledKernel) -> Result<String, String> {
    let obj_path = Path::new("/tmp/silica_dot_opt.o");
    let driver_c = Path::new("/tmp/silica_dot_driver.c");
    let driver_bin = Path::new("/tmp/silica_dot_driver");

    write_elf64_object(obj_path, compiled)?;

    let c_driver_src = r#"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern float dot_filtered_opt(const float *a, const float *b, int64_t n, float thresh);

int main(void) {
    const int64_t n = 4096;
    float *a = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    float *b = (float *)aligned_alloc(64, (size_t)n * sizeof(float));
    if (!a || !b) {
        fprintf(stderr, "aligned_alloc failed\n");
        return 2;
    }

    uint64_t s = 0x123456789abcdef1ULL;
    for (int64_t i = 0; i < n; i++) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        float va = ((float)((s * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f) * 2.0f - 1.0f;
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        float vb = ((float)((s * 0x2545F4914F6CDD1DULL) >> 40) / 16777216.0f) * 2.0f - 1.0f;
        a[i] = va;
        b[i] = vb;
    }

    double ref = 0.0;
    for (int64_t i = 0; i < n; i++) {
        if (a[i] > 0.0f) {
            ref += (double)a[i] * (double)b[i];
        }
    }

    float got = dot_filtered_opt(a, b, n, 0.0f);
    double denom = fabs(ref) > 1.0 ? fabs(ref) : 1.0;
    double rel_err = fabs((double)got - ref) / denom;
    printf("got=%.6f ref=%.6f rel_err=%.2e", (double)got, ref, rel_err);

    free(a);
    free(b);
    return rel_err < 1e-4 ? 0 : 1;
}
"#;

    fs::write(driver_c, c_driver_src)
        .map_err(|e| format!("failed to write '{}': {e}", driver_c.display()))?;

    let link_out = Command::new("gcc")
        .args([
            "-O2",
            driver_c.to_str().unwrap(),
            obj_path.to_str().unwrap(),
            "-o",
            driver_bin.to_str().unwrap(),
            "-lm",
        ])
        .output()
        .map_err(|e| format!("failed to invoke gcc: {e}"))?;

    if !link_out.status.success() {
        return Err(format!(
            "gcc link failed: {}",
            String::from_utf8_lossy(&link_out.stderr).trim()
        ));
    }

    let run_out = Command::new(driver_bin)
        .output()
        .map_err(|e| format!("failed to run '{}': {e}", driver_bin.display()))?;

    let stdout = String::from_utf8_lossy(&run_out.stdout).trim().to_string();
    if run_out.status.success() {
        Ok(stdout)
    } else {
        Err(format!(
            "driver exited with {}: {}",
            run_out.status,
            if stdout.is_empty() {
                String::from_utf8_lossy(&run_out.stderr).trim().to_string()
            } else {
                stdout
            }
        ))
    }
}

// ============================================================================
// Controlled A/B Experiment Evaluators (eval-slc & eval-c)
// ============================================================================

#[derive(Debug, Clone, Copy)]
enum EvalKernel {
    DotFiltered,
    SaxpyStream,
    ClampWeightedSum,
}

impl EvalKernel {
    fn parse(id: &str) -> Result<Self, String> {
        match id {
            "dot_filtered" => Ok(Self::DotFiltered),
            "saxpy_stream" => Ok(Self::SaxpyStream),
            "clamp_weighted_sum" => Ok(Self::ClampWeightedSum),
            other => Err(format!(
                "unknown kernel_id '{other}' (expected dot_filtered, saxpy_stream, or clamp_weighted_sum)"
            )),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::DotFiltered => "dot_filtered",
            Self::SaxpyStream => "saxpy_stream",
            Self::ClampWeightedSum => "clamp_weighted_sum",
        }
    }
}

struct EvalArgs {
    kernel: EvalKernel,
    file_path: PathBuf,
    log_path: PathBuf,
    iter: usize,
}

fn parse_eval_args(subcmd: &str, args: &[String]) -> Result<EvalArgs, String> {
    let usage = format!("usage: silica {subcmd} <kernel_id> <file> --log <path.jsonl> --iter <n>");
    if args.len() < 2 {
        return Err(usage);
    }
    let kernel = EvalKernel::parse(&args[0])?;
    let file_path = PathBuf::from(&args[1]);
    let mut log_path: Option<PathBuf> = None;
    let mut iter: Option<usize> = None;

    let mut idx = 2;
    while idx < args.len() {
        match args[idx].as_str() {
            "--log" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| format!("missing value for --log\n{usage}"))?;
                log_path = Some(PathBuf::from(val));
            }
            "--iter" => {
                idx += 1;
                let val = args.get(idx).ok_or_else(|| format!("missing value for --iter\n{usage}"))?;
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iter value '{val}' (expected non-negative integer)"))?;
                iter = Some(parsed);
            }
            other => {
                return Err(format!("unexpected argument '{other}'\n{usage}"));
            }
        }
        idx += 1;
    }

    let log_path = log_path.ok_or_else(|| format!("missing required --log <path.jsonl>\n{usage}"))?;
    let iter = iter.ok_or_else(|| format!("missing required --iter <n>\n{usage}"))?;

    Ok(EvalArgs {
        kernel,
        file_path,
        log_path,
        iter,
    })
}

/// Runs deterministic verification + hardware perf measurement on a loaded kernel symbol.
fn evaluate_kernel_symbol(kernel: EvalKernel, fn_ptr: *const u8) -> (bool, PerfReport) {
    match kernel {
        EvalKernel::DotFiltered => {
            const N: usize = 1_048_576;
            const ITERS: usize = 30;
            const THRESH: f32 = 0.0;

            let mut a = AlignedBuffer::new_zeroed(N);
            let mut b = AlignedBuffer::new_zeroed(N);
            fill_random_unit(a.as_mut_slice(), 0x51C1_CA01_DEAD_BEEF);
            fill_random_unit(b.as_mut_slice(), 0x51C1_CA02_CAFE_BABE);
            let expected = spec_dot_filtered(a.as_slice(), b.as_slice(), THRESH);

            // SAFETY: Caller guarantees `fn_ptr` matches `DotFn` System V AMD64 ABI.
            let func: DotFn = unsafe { std::mem::transmute(fn_ptr) };
            let got = unsafe { func(a.as_ptr(), b.as_ptr(), N as i64, THRESH) };
            let verified = verify_scalar(got, expected);

            for _ in 0..2 {
                black_box(unsafe { func(a.as_ptr(), b.as_ptr(), N as i64, THRESH) });
            }
            let report = PerfSession::measure(ITERS, N, || {
                let v = unsafe { func(a.as_ptr(), b.as_ptr(), N as i64, THRESH) };
                black_box(v);
            });
            (verified, report)
        }
        EvalKernel::SaxpyStream => {
            const N: usize = 4_194_304;
            const ITERS: usize = 15;
            const ALPHA: f32 = 2.5;

            let mut a = AlignedBuffer::new_zeroed(N);
            let mut b = AlignedBuffer::new_zeroed(N);
            let mut out = AlignedBuffer::new_zeroed(N);
            let mut expected = AlignedBuffer::new_zeroed(N);
            fill_random_unit(a.as_mut_slice(), 0x51C1_CA03_1234_5678);
            fill_random_unit(b.as_mut_slice(), 0x51C1_CA04_9ABC_DEF0);
            spec_saxpy(a.as_slice(), b.as_slice(), ALPHA, expected.as_mut_slice());

            // SAFETY: Caller guarantees `fn_ptr` matches `SaxpyFn` System V AMD64 ABI.
            let func: SaxpyFn = unsafe { std::mem::transmute(fn_ptr) };
            unsafe {
                func(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), N as i64, ALPHA);
            }
            let verified = verify_slice_max_abs(out.as_slice(), expected.as_slice(), 1e-4);

            for _ in 0..2 {
                unsafe {
                    func(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), N as i64, ALPHA);
                }
                black_box(out.as_slice()[0]);
            }
            let report = PerfSession::measure(ITERS, N, || {
                unsafe {
                    func(a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), N as i64, ALPHA);
                }
                black_box(out.as_slice()[0]);
            });
            (verified, report)
        }
        EvalKernel::ClampWeightedSum => {
            const N: usize = 262_144;
            const ITERS: usize = 80;
            const LO: f32 = -0.25;
            const HI: f32 = 0.25;

            let mut a = AlignedBuffer::new_zeroed(N);
            let mut b = AlignedBuffer::new_zeroed(N);
            fill_random_unit(a.as_mut_slice(), 0x51C1_CA05_F00D_FACE);
            fill_random_unit(b.as_mut_slice(), 0x51C1_CA06_B16B_00B5);
            let expected = spec_clamp_weighted_sum(a.as_slice(), b.as_slice(), LO, HI);

            // SAFETY: Caller guarantees `fn_ptr` matches `ClampSumFn` System V AMD64 ABI.
            let func: ClampSumFn = unsafe { std::mem::transmute(fn_ptr) };
            let got = unsafe { func(a.as_ptr(), b.as_ptr(), N as i64, LO, HI) };
            let verified = verify_scalar(got, expected);

            for _ in 0..2 {
                black_box(unsafe { func(a.as_ptr(), b.as_ptr(), N as i64, LO, HI) });
            }
            let report = PerfSession::measure(ITERS, N, || {
                let v = unsafe { func(a.as_ptr(), b.as_ptr(), N as i64, LO, HI) };
                black_box(v);
            });
            (verified, report)
        }
    }
}

struct EvalLogRow<'a> {
    arm: &'a str,
    kernel: &'a str,
    iter: usize,
    compiled: bool,
    verified: bool,
    compile_time_us: u64,
    code_size_bytes: Option<usize>,
    perf: Option<&'a PerfReport>,
    error: Option<&'a str>,
}

fn json_escape_str(s: &str) -> String {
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

fn json_f64_val(v: f64) -> String {
    if v.is_finite() {
        format!("{:.4}", v)
    } else {
        "null".to_string()
    }
}

fn json_opt_f64_val(v: Option<f64>) -> String {
    match v {
        Some(x) => json_f64_val(x),
        None => "null".to_string(),
    }
}

fn json_opt_u64_val(v: Option<u64>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_usize_val(v: Option<usize>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "null".to_string(),
    }
}

fn format_eval_log_line(row: &EvalLogRow<'_>) -> String {
    let cycles = row.perf.and_then(|p| p.cycles_per_elem);
    let ipc = row.perf.and_then(|p| p.ipc);
    let br_miss = row.perf.and_then(|p| p.branch_miss_rate);
    let l1d = row.perf.and_then(|p| p.l1d_misses_per_1k_elems);
    let ns = row.perf.map(|p| p.ns_per_elem);
    let err_json = match row.error {
        Some(e) => json_escape_str(e),
        None => "null".to_string(),
    };

    format!(
        "{{\"arm\":{},\"kernel\":{},\"iter\":{},\"compiled\":{},\"verified\":{},\"compile_time_us\":{},\"code_size_bytes\":{},\"cycles_per_elem\":{},\"ipc\":{},\"branch_miss_rate\":{},\"l1d_misses_per_1k\":{},\"ns_per_elem\":{},\"error\":{}}}",
        json_escape_str(row.arm),
        json_escape_str(row.kernel),
        row.iter,
        row.compiled,
        row.verified,
        row.compile_time_us,
        json_opt_usize_val(row.code_size_bytes),
        json_opt_f64_val(cycles),
        json_opt_f64_val(ipc),
        json_opt_f64_val(br_miss),
        json_opt_f64_val(l1d),
        json_opt_f64_val(ns),
        err_json,
    )
}

fn append_jsonl(path: &Path, line: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create log directory '{}': {e}", parent.display()))?;
        }
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("failed to open log '{}': {e}", path.display()))?;
    writeln!(file, "{line}").map_err(|e| format!("failed to write log '{}': {e}", path.display()))
}

fn format_c_eval_stdout(
    kernel: &str,
    compile_time_us: u64,
    verified: bool,
    perf: &PerfReport,
) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"arm\": \"c\",");
    let _ = writeln!(out, "  \"kernel\": {},", json_escape_str(kernel));
    let _ = writeln!(out, "  \"compile_time_us\": {},", compile_time_us);
    let _ = writeln!(out, "  \"verified\": {},", verified);
    out.push_str("  \"dynamic_perf\": {\n");
    let _ = writeln!(out, "    \"iters\": {},", perf.iters);
    let _ = writeln!(out, "    \"elems_per_iter\": {},", perf.elems_per_iter);
    let _ = writeln!(out, "    \"total_elems\": {},", perf.total_elems);
    let _ = writeln!(out, "    \"elapsed_ns\": {},", perf.elapsed_ns);
    out.push_str("    \"counters\": {\n");
    let _ = writeln!(
        out,
        "      \"cpu_cycles\": {},",
        json_opt_u64_val(perf.counters.cpu_cycles)
    );
    let _ = writeln!(
        out,
        "      \"instructions\": {},",
        json_opt_u64_val(perf.counters.instructions)
    );
    let _ = writeln!(
        out,
        "      \"branch_instructions\": {},",
        json_opt_u64_val(perf.counters.branch_instructions)
    );
    let _ = writeln!(
        out,
        "      \"branch_misses\": {},",
        json_opt_u64_val(perf.counters.branch_misses)
    );
    let _ = writeln!(
        out,
        "      \"l1d_read_misses\": {},",
        json_opt_u64_val(perf.counters.l1d_read_misses)
    );
    let _ = writeln!(out, "      \"elapsed_ns\": {}", perf.counters.elapsed_ns);
    out.push_str("    },\n");
    let _ = writeln!(
        out,
        "    \"cycles_per_elem\": {},",
        json_opt_f64_val(perf.cycles_per_elem)
    );
    let _ = writeln!(out, "    \"ipc\": {},", json_opt_f64_val(perf.ipc));
    let _ = writeln!(
        out,
        "    \"branch_miss_rate\": {},",
        json_opt_f64_val(perf.branch_miss_rate)
    );
    let _ = writeln!(
        out,
        "    \"l1d_misses_per_1k_elems\": {},",
        json_opt_f64_val(perf.l1d_misses_per_1k_elems)
    );
    let _ = writeln!(out, "    \"ns_per_elem\": {},", json_f64_val(perf.ns_per_elem));
    let _ = writeln!(
        out,
        "    \"gflops_or_gelem_s\": {}",
        json_f64_val(perf.gflops_or_gelem_s)
    );
    out.push_str("  }\n");
    out.push('}');
    out
}

fn cmd_eval_slc(args: &[String]) -> Result<(), String> {
    let opts = parse_eval_args("eval-slc", args)?;
    let kernel_name = opts.kernel.name();
    let src = fs::read_to_string(&opts.file_path)
        .map_err(|e| format!("failed to read '{}': {e}", opts.file_path.display()))?;

    let start = Instant::now();
    let compile_res: Result<(Kernel, CompiledKernel, JitKernel), String> = (|| {
        let module = parse_module(&src)?;
        let kernel = module
            .kernels
            .into_iter()
            .find(|k| k.name == kernel_name)
            .ok_or_else(|| {
                format!(
                    "expected kernel symbol '{kernel_name}' not found in '{}'",
                    opts.file_path.display()
                )
            })?;
        let compiled = compile_kernel(&kernel)?;
        let jit = JitKernel::from_compiled(&compiled)?;
        Ok((kernel, compiled, jit))
    })();

    match compile_res {
        Err(err) => {
            let compile_time_us = start.elapsed().as_micros() as u64;
            let row = EvalLogRow {
                arm: "silica",
                kernel: kernel_name,
                iter: opts.iter,
                compiled: false,
                verified: false,
                compile_time_us,
                code_size_bytes: None,
                perf: None,
                error: Some(&err),
            };
            let line = format_eval_log_line(&row);
            append_jsonl(&opts.log_path, &line)?;
            println!("{line}");
            Ok(())
        }
        Ok((kernel, compiled, jit)) => {
            let (verified, perf) = evaluate_kernel_symbol(opts.kernel, jit.as_ptr());
            let row = EvalLogRow {
                arm: "silica",
                kernel: kernel_name,
                iter: opts.iter,
                compiled: true,
                verified,
                compile_time_us: compiled.compile_time_us,
                code_size_bytes: Some(compiled.machine_code.len()),
                perf: Some(&perf),
                error: None,
            };
            let line = format_eval_log_line(&row);
            append_jsonl(&opts.log_path, &line)?;

            let report = build_diagnostics(&kernel, &compiled, Some(perf), Some(verified));
            println!("{}", report.to_json());
            Ok(())
        }
    }
}

fn cmd_eval_c(args: &[String]) -> Result<(), String> {
    let opts = parse_eval_args("eval-c", args)?;
    let kernel_name = opts.kernel.name();
    if !opts.file_path.exists() {
        return Err(format!("file not found: '{}'", opts.file_path.display()));
    }

    let so_path = PathBuf::from(format!("/tmp/silica_eval_c_{}.so", process::id()));
    let start = Instant::now();
    let output = Command::new("gcc")
        .args([
            "-O3",
            "-march=native",
            "-ffast-math",
            "-shared",
            "-fPIC",
            opts.file_path.to_str().ok_or("invalid UTF-8 in C file path")?,
            "-o",
            so_path.to_str().ok_or("invalid UTF-8 in temp .so path")?,
            "-lm",
        ])
        .output()
        .map_err(|e| format!("failed to invoke gcc: {e}"))?;
    let compile_time_us = start.elapsed().as_micros() as u64;

    if !output.status.success() {
        let _ = fs::remove_file(&so_path);
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let err_msg = if stderr.is_empty() {
            format!("gcc exited with {}", output.status)
        } else {
            stderr
        };
        let row = EvalLogRow {
            arm: "c",
            kernel: kernel_name,
            iter: opts.iter,
            compiled: false,
            verified: false,
            compile_time_us,
            code_size_bytes: None,
            perf: None,
            error: Some(&err_msg),
        };
        let line = format_eval_log_line(&row);
        append_jsonl(&opts.log_path, &line)?;
        println!("{line}");
        return Ok(());
    }

    let load_res: Result<(DynLib, *const u8), String> = (|| {
        let lib = DynLib::open(&so_path)?;
        let sym = lib.symbol(kernel_name)?;
        Ok((lib, sym))
    })();

    let (lib, fn_ptr) = match load_res {
        Ok(pair) => pair,
        Err(err) => {
            let _ = fs::remove_file(&so_path);
            let row = EvalLogRow {
                arm: "c",
                kernel: kernel_name,
                iter: opts.iter,
                compiled: false,
                verified: false,
                compile_time_us,
                code_size_bytes: None,
                perf: None,
                error: Some(&err),
            };
            let line = format_eval_log_line(&row);
            append_jsonl(&opts.log_path, &line)?;
            println!("{line}");
            return Ok(());
        }
    };

    let (verified, perf) = evaluate_kernel_symbol(opts.kernel, fn_ptr);
    drop(lib);
    let _ = fs::remove_file(&so_path);

    let row = EvalLogRow {
        arm: "c",
        kernel: kernel_name,
        iter: opts.iter,
        compiled: true,
        verified,
        compile_time_us,
        code_size_bytes: None,
        perf: Some(&perf),
        error: None,
    };
    let line = format_eval_log_line(&row);
    append_jsonl(&opts.log_path, &line)?;

    println!(
        "{}",
        format_c_eval_stdout(kernel_name, compile_time_us, verified, &perf)
    );
    Ok(())
}
