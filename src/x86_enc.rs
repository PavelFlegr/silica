#![allow(dead_code)]
//! Zero-dependency x86-64 + VEX (AVX2 / FMA) machine code emitter for Silica.
//!
//! Emits exact, deterministic x86-64 scalar and VEX-encoded AVX/AVX2/FMA bytes
//! with full ModRM/SIB/displacement edge-case handling, forward/backward rel32
//! label patching, and canonical multi-byte NOP alignment for loop headers.

/// 64-bit general-purpose registers (hardware encoding order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Gpr {
    Rax = 0,
    Rcx = 1,
    Rdx = 2,
    Rbx = 3,
    Rsp = 4,
    Rbp = 5,
    Rsi = 6,
    Rdi = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
}

impl Gpr {
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn low3(self) -> u8 {
        (self as u8) & 0x07
    }

    #[inline]
    pub const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 0x01
    }

    #[inline]
    pub const fn is_ext(self) -> bool {
        (self as u8) >= 8
    }
}

/// 128-bit XMM / 256-bit YMM vector registers (hardware encoding order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Ymm {
    Ymm0 = 0,
    Ymm1 = 1,
    Ymm2 = 2,
    Ymm3 = 3,
    Ymm4 = 4,
    Ymm5 = 5,
    Ymm6 = 6,
    Ymm7 = 7,
    Ymm8 = 8,
    Ymm9 = 9,
    Ymm10 = 10,
    Ymm11 = 11,
    Ymm12 = 12,
    Ymm13 = 13,
    Ymm14 = 14,
    Ymm15 = 15,
}

impl Ymm {
    #[inline]
    pub const fn code(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn low3(self) -> u8 {
        (self as u8) & 0x07
    }

    #[inline]
    pub const fn hi(self) -> u8 {
        ((self as u8) >> 3) & 0x01
    }

    #[inline]
    pub const fn is_ext(self) -> bool {
        (self as u8) >= 8
    }
}

/// x86-64 memory operand: `[base + index * scale + disp]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mem {
    pub base: Gpr,
    pub index: Option<(Gpr, u8)>,
    pub disp: i32,
}

impl Mem {
    #[inline]
    pub const fn base(base: Gpr) -> Self {
        Self { base, index: None, disp: 0 }
    }

    #[inline]
    pub const fn base_disp(base: Gpr, disp: i32) -> Self {
        Self { base, index: None, disp }
    }

    #[inline]
    pub const fn sib(base: Gpr, index: Gpr, scale: u8, disp: i32) -> Self {
        Self { base, index: Some((index, scale)), disp }
    }

    #[inline]
    const fn x_bit(self) -> u8 {
        match self.index {
            Some((idx, _)) => idx.hi(),
            None => 0,
        }
    }

    #[inline]
    const fn b_bit(self) -> u8 {
        self.base.hi()
    }
}

/// Condition codes for `jcc` and `cmovcc`.
///
/// Use signed `L/Le/G/Ge` for `i64` comparisons and unsigned `A/Ae/B/Be` for
/// `vucomiss` float comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cond {
    E,
    Ne,
    L,
    Le,
    G,
    Ge,
    A,
    Ae,
    B,
    Be,
}

impl Cond {
    #[inline]
    pub const fn cc(self) -> u8 {
        match self {
            Cond::B => 0x2,
            Cond::Ae => 0x3,
            Cond::E => 0x4,
            Cond::Ne => 0x5,
            Cond::Be => 0x6,
            Cond::A => 0x7,
            Cond::L => 0xC,
            Cond::Ge => 0xD,
            Cond::Le => 0xE,
            Cond::G => 0xF,
        }
    }
}

/// AVX `vcmpss` / `vcmpps` predicate immediates.
pub mod vcmp {
    pub const EQ: u8 = 0;  // EQ_OQ
    pub const LT: u8 = 1;  // LT_OS
    pub const LE: u8 = 2;  // LE_OS
    pub const NEQ: u8 = 4; // NEQ_UQ
    pub const GE: u8 = 13; // GE_OS (NLT)
    pub const GT: u8 = 14; // GT_OS (NLE)
}

/// Label handle for forward and backward jump targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Label(pub usize);

/// Low-level x86-64 + AVX2/FMA machine code emitter.
#[derive(Debug, Default)]
pub struct Assembler {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, Label)>,
}

impl Assembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current byte offset in the emitted code buffer.
    #[inline]
    pub fn offset(&self) -> usize {
        self.code.len()
    }

    /// Raw emitted bytes so far (before label patching if `finish` hasn't run).
    #[inline]
    pub fn code(&self) -> &[u8] {
        &self.code
    }

    /// Allocate a new unbound label.
    pub fn create_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    /// Bind `label` to the current code offset.
    pub fn bind_label(&mut self, label: Label) {
        assert!(
            self.labels[label.0].is_none(),
            "label {} bound more than once",
            label.0
        );
        self.labels[label.0] = Some(self.code.len());
    }

    /// Patch all pending rel32 jump fixups and return the final machine code bytes.
    pub fn finish(mut self) -> Vec<u8> {
        for (fixup_offset, label) in self.fixups {
            let target = self.labels[label.0]
                .unwrap_or_else(|| panic!("label {} was referenced but never bound", label.0));
            let next_rip = (fixup_offset + 4) as isize;
            let rel = (target as isize) - next_rip;
            let rel32 = i32::try_from(rel)
                .unwrap_or_else(|_| panic!("rel32 displacement out of range: {rel}"));
            self.code[fixup_offset..fixup_offset + 4].copy_from_slice(&rel32.to_le_bytes());
        }
        self.code
    }

    /// Align the current code offset to `align` bytes (must be a power of two)
    /// using canonical Intel/AMD multi-byte NOP sequences.
    pub fn align_code(&mut self, align: usize) {
        assert!(align.is_power_of_two(), "alignment must be a power of two, got {align}");
        let rem = self.code.len() & (align - 1);
        if rem == 0 {
            return;
        }
        let mut pad = align - rem;
        while pad > 0 {
            let chunk = pad.min(9);
            let nop: &[u8] = match chunk {
                1 => &[0x90],
                2 => &[0x66, 0x90],
                3 => &[0x0F, 0x1F, 0x00],
                4 => &[0x0F, 0x1F, 0x40, 0x00],
                5 => &[0x0F, 0x1F, 0x44, 0x00, 0x00],
                6 => &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
                7 => &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
                8 => &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
                9 => &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
                _ => unreachable!(),
            };
            self.code.extend_from_slice(nop);
            pad -= chunk;
        }
    }

    // -------------------------------------------------------------------------
    // Internal prefix & operand encoding helpers
    // -------------------------------------------------------------------------

    #[inline]
    fn emit_u8(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline]
    fn emit_i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_i64(&mut self, v: i64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn emit_rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let rex = 0x40 | ((w as u8) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if rex != 0x40 {
            self.emit_u8(rex);
        }
    }

    #[inline]
    fn emit_modrm_rr(&mut self, reg: u8, rm: u8) {
        self.emit_u8(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    /// Emit ModRM, optional SIB, and optional disp8/disp32 for a memory operand.
    fn emit_modrm_mem(&mut self, reg: u8, mem: Mem) {
        let base_low = mem.base.low3();
        // RSP (4) and R12 (12 -> low3=4) always require a SIB byte as base.
        let needs_sib = mem.index.is_some() || base_low == 4;

        // RBP (5) and R13 (13 -> low3=5) cannot use mod=00 with disp=0 (that
        // encodes RIP-relative addressing); they require mod=01 with disp8=0.
        let (mod_bits, disp_mode) = if mem.disp == 0 && base_low != 5 {
            (0b00u8, 0u8)
        } else if mem.disp >= -128 && mem.disp <= 127 {
            (0b01u8, 1u8)
        } else {
            (0b10u8, 4u8)
        };

        let rm_low = if needs_sib { 0b100 } else { base_low };
        self.emit_u8((mod_bits << 6) | ((reg & 7) << 3) | rm_low);

        if needs_sib {
            let sib = match mem.index {
                Some((idx, scale)) => {
                    assert!(
                        idx != Gpr::Rsp,
                        "RSP cannot be encoded as a SIB index register"
                    );
                    let ss = match scale {
                        1 => 0b00,
                        2 => 0b01,
                        4 => 0b10,
                        8 => 0b11,
                        _ => panic!("invalid SIB scale {scale}; expected 1, 2, 4, or 8"),
                    };
                    (ss << 6) | (idx.low3() << 3) | base_low
                }
                None => {
                    // index = 0b100 means "no index register"
                    (0b100 << 3) | base_low
                }
            };
            self.emit_u8(sib);
        }

        match disp_mode {
            0 => {}
            1 => self.emit_u8(mem.disp as i8 as u8),
            4 => self.emit_i32(mem.disp),
            _ => unreachable!(),
        }
    }

    /// Emit 2-byte (`C5`) or 3-byte (`C4`) VEX prefix.
    ///
    /// - `r, x, b`: un-inverted extension bits (0 or 1)
    /// - `map`: `1` = `0F`, `2` = `0F38`, `3` = `0F3A`
    /// - `w`: `W` bit (`false` = W0, `true` = W1)
    /// - `vvvv`: un-inverted 4-bit register number (pass `0` when unused)
    /// - `l`: `false` = 128-bit (XMM/LIG), `true` = 256-bit (YMM)
    /// - `pp`: `0` = none, `1` = `66`, `2` = `F3`, `3` = `F2`
    #[allow(clippy::too_many_arguments)]
    fn emit_vex(&mut self, r: u8, x: u8, b: u8, map: u8, w: bool, vvvv: u8, l: bool, pp: u8) {
        let inv_r = (!r) & 1;
        let inv_x = (!x) & 1;
        let inv_b = (!b) & 1;
        let inv_vvvv = (!vvvv) & 0x0F;

        if x == 0 && b == 0 && map == 1 && !w {
            self.emit_u8(0xC5);
            self.emit_u8((inv_r << 7) | (inv_vvvv << 3) | ((l as u8) << 2) | (pp & 3));
        } else {
            self.emit_u8(0xC4);
            self.emit_u8((inv_r << 7) | (inv_x << 6) | (inv_b << 5) | (map & 0x1F));
            self.emit_u8(((w as u8) << 7) | (inv_vvvv << 3) | ((l as u8) << 2) | (pp & 3));
        }
    }

    // -------------------------------------------------------------------------
    // Control Flow
    // -------------------------------------------------------------------------

    /// Unconditional near jump (`jmp rel32`).
    pub fn jmp(&mut self, target: Label) {
        self.emit_u8(0xE9);
        let fixup_pos = self.code.len();
        self.emit_i32(0);
        self.fixups.push((fixup_pos, target));
    }

    /// Conditional near jump (`jcc rel32`).
    pub fn jcc(&mut self, cond: Cond, target: Label) {
        self.emit_u8(0x0F);
        self.emit_u8(0x80 | cond.cc());
        let fixup_pos = self.code.len();
        self.emit_i32(0);
        self.fixups.push((fixup_pos, target));
    }

    // -------------------------------------------------------------------------
    // Scalar GPR Instructions
    // -------------------------------------------------------------------------

    pub fn push(&mut self, r: Gpr) {
        if r.is_ext() {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x50 | r.low3());
    }

    pub fn pop(&mut self, r: Gpr) {
        if r.is_ext() {
            self.emit_u8(0x41);
        }
        self.emit_u8(0x58 | r.low3());
    }

    pub fn ret(&mut self) {
        self.emit_u8(0xC3);
    }

    /// `mov dst, src` (64-bit).
    pub fn mov_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), 0, dst.hi());
        self.emit_u8(0x89);
        self.emit_modrm_rr(src.low3(), dst.low3());
    }

    /// `movabs dst, imm64`.
    pub fn mov_ri64(&mut self, dst: Gpr, imm64: i64) {
        self.emit_rex(true, 0, 0, dst.hi());
        self.emit_u8(0xB8 | dst.low3());
        self.emit_i64(imm64);
    }

    /// `mov dst, imm32` (sign-extended to 64-bit).
    pub fn mov_ri32_sext(&mut self, dst: Gpr, imm32: i32) {
        self.emit_rex(true, 0, 0, dst.hi());
        self.emit_u8(0xC7);
        self.emit_modrm_rr(0, dst.low3());
        self.emit_i32(imm32);
    }

    /// `mov dst, [mem]` (64-bit load).
    pub fn mov_rm(&mut self, dst: Gpr, mem: Mem) {
        self.emit_rex(true, dst.hi(), mem.x_bit(), mem.b_bit());
        self.emit_u8(0x8B);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `mov [mem], src` (64-bit store).
    pub fn mov_mr(&mut self, mem: Mem, src: Gpr) {
        self.emit_rex(true, src.hi(), mem.x_bit(), mem.b_bit());
        self.emit_u8(0x89);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `movsxd dst, [mem]` (`REX.W 63 /r` — loads 32-bit signed int, sign-extends to 64-bit).
    pub fn movsxd_rm(&mut self, dst: Gpr, mem: Mem) {
        self.emit_rex(true, dst.hi(), mem.x_bit(), mem.b_bit());
        self.emit_u8(0x63);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `mov [mem], src32` (`[REX] 89 /r` without REX.W — stores 32-bit int).
    pub fn mov_mr32(&mut self, mem: Mem, src: Gpr) {
        self.emit_rex(false, src.hi(), mem.x_bit(), mem.b_bit());
        self.emit_u8(0x89);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `movzx dst, byte ptr [mem]` (`REX.W 0F B6 /r` — loads u8, zero-extends to 64-bit).
    pub fn movzx_rm8(&mut self, dst: Gpr, mem: Mem) {
        self.emit_rex(true, dst.hi(), mem.x_bit(), mem.b_bit());
        self.emit_u8(0x0F);
        self.emit_u8(0xB6);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `movzx dst, word ptr [mem]` (`REX.W 0F B7 /r` — loads u16, zero-extends to 64-bit).
    pub fn movzx_rm16(&mut self, dst: Gpr, mem: Mem) {
        self.emit_rex(true, dst.hi(), mem.x_bit(), mem.b_bit());
        self.emit_u8(0x0F);
        self.emit_u8(0xB7);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `mov byte ptr [mem], src8` (`[REX] 88 /r` — stores low 8 bits of `src`).
    ///
    /// Emits a REX prefix whenever `src` is `Rsp`/`Rbp`/`Rsi`/`Rdi` (codes 4..=7)
    /// so `spl`/`bpl`/`sil`/`dil` are addressed instead of `ah`/`ch`/`dh`/`bh`.
    pub fn mov_mr8(&mut self, mem: Mem, src: Gpr) {
        let rex = 0x40 | (src.hi() << 2) | (mem.x_bit() << 1) | mem.b_bit();
        if rex != 0x40 || src.code() >= 4 {
            self.emit_u8(rex);
        }
        self.emit_u8(0x88);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `add dst, src` (64-bit).
    pub fn add_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), 0, dst.hi());
        self.emit_u8(0x01);
        self.emit_modrm_rr(src.low3(), dst.low3());
    }

    /// `sub dst, src` (64-bit).
    pub fn sub_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), 0, dst.hi());
        self.emit_u8(0x29);
        self.emit_modrm_rr(src.low3(), dst.low3());
    }

    /// `imul dst, src` (64-bit signed multiply).
    pub fn imul_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xAF);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `add dst, imm32` (64-bit, uses imm8 form when in `-128..=127`).
    pub fn add_ri32(&mut self, dst: Gpr, imm32: i32) {
        self.emit_rex(true, 0, 0, dst.hi());
        if (-128..=127).contains(&imm32) {
            self.emit_u8(0x83);
            self.emit_modrm_rr(0, dst.low3());
            self.emit_u8(imm32 as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_rr(0, dst.low3());
            self.emit_i32(imm32);
        }
    }

    /// `sub dst, imm32` (64-bit, uses imm8 form when in `-128..=127`).
    pub fn sub_ri32(&mut self, dst: Gpr, imm32: i32) {
        self.emit_rex(true, 0, 0, dst.hi());
        if (-128..=127).contains(&imm32) {
            self.emit_u8(0x83);
            self.emit_modrm_rr(5, dst.low3());
            self.emit_u8(imm32 as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_rr(5, dst.low3());
            self.emit_i32(imm32);
        }
    }

    /// `shl dst, imm8` (64-bit).
    pub fn shl_ri8(&mut self, dst: Gpr, imm8: u8) {
        self.emit_rex(true, 0, 0, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm_rr(4, dst.low3());
        self.emit_u8(imm8);
    }

    /// `shr dst, imm8` (64-bit logical shift right, `REX.W C1 /5 ib`).
    pub fn shr_ri8(&mut self, dst: Gpr, imm8: u8) {
        self.emit_rex(true, 0, 0, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm_rr(5, dst.low3());
        self.emit_u8(imm8);
    }

    /// `sar dst, imm8` (64-bit arithmetic shift right, `REX.W C1 /7 ib`).
    pub fn sar_ri8(&mut self, dst: Gpr, imm8: u8) {
        self.emit_rex(true, 0, 0, dst.hi());
        self.emit_u8(0xC1);
        self.emit_modrm_rr(7, dst.low3());
        self.emit_u8(imm8);
    }

    /// `and dst, src` (64-bit, `REX.W 21 /r`).
    pub fn and_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), 0, dst.hi());
        self.emit_u8(0x21);
        self.emit_modrm_rr(src.low3(), dst.low3());
    }

    /// `or dst, src` (64-bit, `REX.W 09 /r`).
    pub fn or_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), 0, dst.hi());
        self.emit_u8(0x09);
        self.emit_modrm_rr(src.low3(), dst.low3());
    }

    /// `and dst, imm32` (64-bit, uses imm8 form `83 /4 ib` when in `-128..=127`).
    pub fn and_ri32(&mut self, dst: Gpr, imm32: i32) {
        self.emit_rex(true, 0, 0, dst.hi());
        if (-128..=127).contains(&imm32) {
            self.emit_u8(0x83);
            self.emit_modrm_rr(4, dst.low3());
            self.emit_u8(imm32 as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_rr(4, dst.low3());
            self.emit_i32(imm32);
        }
    }

    /// `xor dst, src` (64-bit).
    pub fn xor_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, src.hi(), 0, dst.hi());
        self.emit_u8(0x31);
        self.emit_modrm_rr(src.low3(), dst.low3());
    }

    /// `popcnt dst, src` (64-bit, `F3 REX.W 0F B8 /r`).
    pub fn popcnt_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_u8(0xF3);
        self.emit_rex(true, dst.hi(), 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xB8);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `tzcnt dst, src` (64-bit BMI1, `F3 REX.W 0F BC /r`).
    pub fn tzcnt_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_u8(0xF3);
        self.emit_rex(true, dst.hi(), 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0xBC);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `movsxd dst, src32` (`REX.W 63 /r` — sign-extends 32-bit GPR to 64-bit).
    pub fn movsxd_rr(&mut self, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), 0, src.hi());
        self.emit_u8(0x63);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `sfence` (`0F AE F8` — store fence for non-temporal stores).
    pub fn sfence(&mut self) {
        self.code.extend_from_slice(&[0x0F, 0xAE, 0xF8]);
    }

    /// `cmp a, b` (64-bit, computes `a - b` and updates flags).
    pub fn cmp_rr(&mut self, a: Gpr, b: Gpr) {
        self.emit_rex(true, b.hi(), 0, a.hi());
        self.emit_u8(0x39);
        self.emit_modrm_rr(b.low3(), a.low3());
    }

    /// `cmp a, imm32` (64-bit, uses imm8 form when in `-128..=127`).
    pub fn cmp_ri32(&mut self, a: Gpr, imm32: i32) {
        self.emit_rex(true, 0, 0, a.hi());
        if (-128..=127).contains(&imm32) {
            self.emit_u8(0x83);
            self.emit_modrm_rr(7, a.low3());
            self.emit_u8(imm32 as i8 as u8);
        } else {
            self.emit_u8(0x81);
            self.emit_modrm_rr(7, a.low3());
            self.emit_i32(imm32);
        }
    }

    /// `cmovcc dst, src` (64-bit guaranteed branchless conditional move).
    pub fn cmovcc_rr(&mut self, cond: Cond, dst: Gpr, src: Gpr) {
        self.emit_rex(true, dst.hi(), 0, src.hi());
        self.emit_u8(0x0F);
        self.emit_u8(0x40 | cond.cc());
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    // -------------------------------------------------------------------------
    // Cache Prefetch
    // -------------------------------------------------------------------------

    /// `prefetchnta [mem]` (`0F 18 /0`).
    pub fn prefetch_nta(&mut self, mem: Mem) {
        self.emit_rex(false, 0, mem.x_bit(), mem.b_bit());
        self.emit_u8(0x0F);
        self.emit_u8(0x18);
        self.emit_modrm_mem(0, mem);
    }

    /// `prefetcht0 [mem]` (`0F 18 /1` — all cache levels including L1).
    pub fn prefetch_t0(&mut self, mem: Mem) {
        self.emit_rex(false, 0, mem.x_bit(), mem.b_bit());
        self.emit_u8(0x0F);
        self.emit_u8(0x18);
        self.emit_modrm_mem(1, mem);
    }

    /// `prefetcht1 [mem]` (`0F 18 /2` — L2 and higher).
    pub fn prefetch_t1(&mut self, mem: Mem) {
        self.emit_rex(false, 0, mem.x_bit(), mem.b_bit());
        self.emit_u8(0x0F);
        self.emit_u8(0x18);
        self.emit_modrm_mem(2, mem);
    }

    // -------------------------------------------------------------------------
    // Scalar F32 (VEX-encoded AVX — zero AVX-SSE transition penalties)
    // -------------------------------------------------------------------------

    /// `vmovss dst, [mem]` (`VEX.LIG.F3.0F.WIG 10 /r`).
    pub fn vmovss_rm(&mut self, dst: Ymm, mem: Mem) {
        self.emit_vex(dst.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, false, 2);
        self.emit_u8(0x10);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `vmovss [mem], src` (`VEX.LIG.F3.0F.WIG 11 /r`).
    pub fn vmovss_mr(&mut self, mem: Mem, src: Ymm) {
        self.emit_vex(src.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, false, 2);
        self.emit_u8(0x11);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `vmovss dst, src1, src2` (`VEX.LIG.F3.0F.WIG 10 /r` — merges low f32 of `src2` with upper lanes of `src1`).
    pub fn vmovss_rr(&mut self, dst: Ymm, src1: Ymm, src2: Ymm) {
        self.emit_vex(dst.hi(), 0, src2.hi(), 1, false, src1.code(), false, 2);
        self.emit_u8(0x10);
        self.emit_modrm_rr(dst.low3(), src2.low3());
    }

    /// `vmovaps xmm_dst, xmm_src` (`VEX.128.0F.WIG 28 /r`).
    pub fn vmovaps_xmm_rr(&mut self, dst: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 1, false, 0, false, 0);
        self.emit_u8(0x28);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vmovd xmm_dst, gpr32` (`VEX.128.66.0F.W0 6E /r` — loads 32-bit float bits from GPR).
    pub fn vmovd_xmm_gpr(&mut self, dst: Ymm, src: Gpr) {
        self.emit_vex(dst.hi(), 0, src.hi(), 1, false, 0, false, 1);
        self.emit_u8(0x6E);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vcvtsi2ss xmm_dst, xmm_dst, gpr64` (`VEX.128.F3.0F.W1 2A /r`).
    ///
    /// Sets `vvvv = dst` so upper lanes of `dst` are preserved cleanly.
    pub fn vcvtsi2ss_gpr(&mut self, dst: Ymm, src_gpr: Gpr) {
        self.emit_vex(dst.hi(), 0, src_gpr.hi(), 1, true, dst.code(), false, 2);
        self.emit_u8(0x2A);
        self.emit_modrm_rr(dst.low3(), src_gpr.low3());
    }

    /// `vcvtph2ps xmm_dst, xmm_src` (`VEX.128.66.0F38.W0 13 /r` — F16C 4 x f16 -> 4 x f32).
    pub fn vcvtph2ps_xmm_rr(&mut self, dst: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 2, false, 0, false, 1);
        self.emit_u8(0x13);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vcvtph2ps ymm_dst, [mem]` (`VEX.256.66.0F38.W0 13 /r` — F16C loads 16 bytes = 8 x f16 -> 8 x f32).
    pub fn vcvtph2ps_ymm_rm(&mut self, dst: Ymm, mem: Mem) {
        self.emit_vex(dst.hi(), mem.x_bit(), mem.b_bit(), 2, false, 0, true, 1);
        self.emit_u8(0x13);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `vaddss dst, a, b` (`VEX.LIG.F3.0F.WIG 58 /r`).
    pub fn vaddss(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), false, 2);
        self.emit_u8(0x58);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vsubss dst, a, b` (`VEX.LIG.F3.0F.WIG 5C /r`).
    pub fn vsubss(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), false, 2);
        self.emit_u8(0x5C);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vmulss dst, a, b` (`VEX.LIG.F3.0F.WIG 59 /r`).
    pub fn vmulss(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), false, 2);
        self.emit_u8(0x59);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vfmadd231ss dst, a, b` (`VEX.LIG.66.0F38.W0 B9 /r` — `dst = a * b + dst`).
    pub fn vfmadd231ss(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 2, false, a.code(), false, 1);
        self.emit_u8(0xB9);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vucomiss a, b` (`VEX.LIG.0F.WIG 2E /r` — sets ZF/CF/PF for conditional jumps).
    pub fn vucomiss(&mut self, a: Ymm, b: Ymm) {
        self.emit_vex(a.hi(), 0, b.hi(), 1, false, 0, false, 0);
        self.emit_u8(0x2E);
        self.emit_modrm_rr(a.low3(), b.low3());
    }

    /// `vcmpss dst, a, b, imm8` (`VEX.LIG.F3.0F.WIG C2 /r ib`).
    pub fn vcmpss(&mut self, dst: Ymm, a: Ymm, b: Ymm, imm8: u8) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), false, 2);
        self.emit_u8(0xC2);
        self.emit_modrm_rr(dst.low3(), b.low3());
        self.emit_u8(imm8);
    }

    /// `vblendvps xmm_dst, xmm_false, xmm_true, xmm_mask` (`VEX.128.66.0F3A.W0 4A /r /is4`).
    pub fn vblendvps_xmm(&mut self, dst: Ymm, false_val: Ymm, true_val: Ymm, mask: Ymm) {
        self.emit_vex(dst.hi(), 0, true_val.hi(), 3, false, false_val.code(), false, 1);
        self.emit_u8(0x4A);
        self.emit_modrm_rr(dst.low3(), true_val.low3());
        self.emit_u8(mask.code() << 4);
    }

    // -------------------------------------------------------------------------
    // 256-bit AVX2 / FMA (VEX.256)
    // -------------------------------------------------------------------------

    /// `vxorps ymm_dst, ymm_a, ymm_b` (`VEX.256.0F.WIG 57 /r`).
    pub fn vxorps_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 0);
        self.emit_u8(0x57);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vbroadcastss ymm_dst, xmm_src` (`VEX.256.66.0F38.W0 18 /r`).
    pub fn vbroadcastss_ymm_xmm(&mut self, dst: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 2, false, 0, true, 1);
        self.emit_u8(0x18);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vmovups ymm_dst, [mem]` (`VEX.256.0F.WIG 10 /r`).
    pub fn vmovups_ymm_rm(&mut self, dst: Ymm, mem: Mem) {
        self.emit_vex(dst.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 0);
        self.emit_u8(0x10);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `vmovaps ymm_dst, [mem]` (`VEX.256.0F.WIG 28 /r`).
    pub fn vmovaps_ymm_rm(&mut self, dst: Ymm, mem: Mem) {
        self.emit_vex(dst.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 0);
        self.emit_u8(0x28);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `vmovups [mem], ymm_src` (`VEX.256.0F.WIG 11 /r`).
    pub fn vmovups_ymm_mr(&mut self, mem: Mem, src: Ymm) {
        self.emit_vex(src.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 0);
        self.emit_u8(0x11);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `vmovaps [mem], ymm_src` (`VEX.256.0F.WIG 29 /r`).
    pub fn vmovaps_ymm_mr(&mut self, mem: Mem, src: Ymm) {
        self.emit_vex(src.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 0);
        self.emit_u8(0x29);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `vmovntps [mem], ymm_src` (`VEX.256.0F.WIG 2B /r` — non-temporal streaming store).
    pub fn vmovntps_ymm_mr(&mut self, mem: Mem, src: Ymm) {
        self.emit_vex(src.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 0);
        self.emit_u8(0x2B);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `vmovaps ymm_dst, ymm_src` (`VEX.256.0F.WIG 28 /r`).
    pub fn vmovaps_ymm_rr(&mut self, dst: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 1, false, 0, true, 0);
        self.emit_u8(0x28);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vaddps ymm_dst, ymm_a, ymm_b` (`VEX.256.0F.WIG 58 /r`).
    pub fn vaddps_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 0);
        self.emit_u8(0x58);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vsubps ymm_dst, ymm_a, ymm_b` (`VEX.256.0F.WIG 5C /r`).
    pub fn vsubps_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 0);
        self.emit_u8(0x5C);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vmulps ymm_dst, ymm_a, ymm_b` (`VEX.256.0F.WIG 59 /r`).
    pub fn vmulps_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 0);
        self.emit_u8(0x59);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vmaxps ymm_dst, ymm_a, ymm_b` (`VEX.256.0F.WIG 5F /r`).
    pub fn vmaxps_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 0);
        self.emit_u8(0x5F);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vminps ymm_dst, ymm_a, ymm_b` (`VEX.256.0F.WIG 5D /r`).
    pub fn vminps_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 0);
        self.emit_u8(0x5D);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vsqrtps ymm_dst, ymm_src` (`VEX.256.0F.WIG 51 /r`).
    pub fn vsqrtps_ymm(&mut self, dst: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 1, false, 0, true, 0);
        self.emit_u8(0x51);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vrsqrtps ymm_dst, ymm_src` (`VEX.256.0F.WIG 52 /r`).
    pub fn vrsqrtps_ymm(&mut self, dst: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 1, false, 0, true, 0);
        self.emit_u8(0x52);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vpermps ymm_dst, ymm_indices, ymm_src` (`VEX.256.66.0F38.W0 16 /r`).
    pub fn vpermps_ymm(&mut self, dst: Ymm, indices: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 2, false, indices.code(), true, 1);
        self.emit_u8(0x16);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vfmadd231ps ymm_dst, ymm_a, ymm_b` (`VEX.256.66.0F38.W0 B8 /r` — `dst = a * b + dst`).
    pub fn vfmadd231ps_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 2, false, a.code(), true, 1);
        self.emit_u8(0xB8);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vcmpps ymm_dst, ymm_a, ymm_b, imm8` (`VEX.256.0F.WIG C2 /r ib`).
    pub fn vcmpps_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm, imm8: u8) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 0);
        self.emit_u8(0xC2);
        self.emit_modrm_rr(dst.low3(), b.low3());
        self.emit_u8(imm8);
    }

    /// `vblendvps ymm_dst, ymm_false, ymm_true, ymm_mask` (`VEX.256.66.0F3A.W0 4A /r /is4`).
    pub fn vblendvps_ymm(&mut self, dst: Ymm, false_val: Ymm, true_val: Ymm, mask: Ymm) {
        self.emit_vex(dst.hi(), 0, true_val.hi(), 3, false, false_val.code(), true, 1);
        self.emit_u8(0x4A);
        self.emit_modrm_rr(dst.low3(), true_val.low3());
        self.emit_u8(mask.code() << 4);
    }

    /// `vextractf128 xmm_dst, ymm_src, imm8` (`VEX.256.66.0F3A.W0 19 /r ib`).
    ///
    /// Note: `src_ymm` is encoded in ModRM.reg and `dst_xmm` in ModRM.rm (`MR` encoding).
    pub fn vextractf128(&mut self, dst_xmm: Ymm, src_ymm: Ymm, imm8: u8) {
        self.emit_vex(src_ymm.hi(), 0, dst_xmm.hi(), 3, false, 0, true, 1);
        self.emit_u8(0x19);
        self.emit_modrm_rr(src_ymm.low3(), dst_xmm.low3());
        self.emit_u8(imm8);
    }

    /// `vaddps xmm_dst, xmm_a, xmm_b` (`VEX.128.0F.WIG 58 /r`).
    pub fn vaddps_xmm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), false, 0);
        self.emit_u8(0x58);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vhaddps xmm_dst, xmm_a, xmm_b` (`VEX.128.F2.0F.WIG 7C /r`).
    pub fn vhaddps_xmm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), false, 3);
        self.emit_u8(0x7C);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    // -------------------------------------------------------------------------
    // 256-bit AVX2 Integer (Vec8I32)
    // -------------------------------------------------------------------------

    /// `vpxor ymm_dst, ymm_a, ymm_b` (`VEX.256.66.0F.WIG EF /r`).
    pub fn vpxor_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 1);
        self.emit_u8(0xEF);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vpbroadcastd ymm_dst, xmm_src` (`VEX.256.66.0F38.W0 58 /r`).
    pub fn vpbroadcastd_ymm_xmm(&mut self, dst: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 2, false, 0, true, 1);
        self.emit_u8(0x58);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vmovdqu ymm_dst, [mem]` (`VEX.256.F3.0F.WIG 6F /r`).
    pub fn vmovdqu_ymm_rm(&mut self, dst: Ymm, mem: Mem) {
        self.emit_vex(dst.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 2);
        self.emit_u8(0x6F);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `vmovdqa ymm_dst, [mem]` (`VEX.256.66.0F.WIG 6F /r`).
    pub fn vmovdqa_ymm_rm(&mut self, dst: Ymm, mem: Mem) {
        self.emit_vex(dst.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 1);
        self.emit_u8(0x6F);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `vmovdqu [mem], ymm_src` (`VEX.256.F3.0F.WIG 7F /r`).
    pub fn vmovdqu_ymm_mr(&mut self, mem: Mem, src: Ymm) {
        self.emit_vex(src.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 2);
        self.emit_u8(0x7F);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `vmovdqa [mem], ymm_src` (`VEX.256.66.0F.WIG 7F /r`).
    pub fn vmovdqa_ymm_mr(&mut self, mem: Mem, src: Ymm) {
        self.emit_vex(src.hi(), mem.x_bit(), mem.b_bit(), 1, false, 0, true, 1);
        self.emit_u8(0x7F);
        self.emit_modrm_mem(src.low3(), mem);
    }

    /// `vpmovzxbd ymm_dst, qword ptr [mem]` (`VEX.256.66.0F38.WIG 31 /r` — loads 8 bytes = 8 x u8 -> 8 x i32).
    pub fn vpmovzxbd_ymm_rm(&mut self, dst: Ymm, mem: Mem) {
        self.emit_vex(dst.hi(), mem.x_bit(), mem.b_bit(), 2, false, 0, true, 1);
        self.emit_u8(0x31);
        self.emit_modrm_mem(dst.low3(), mem);
    }

    /// `vpaddd ymm_dst, ymm_a, ymm_b` (`VEX.256.66.0F.WIG FE /r`).
    pub fn vpaddd_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 1);
        self.emit_u8(0xFE);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vpsubd ymm_dst, ymm_a, ymm_b` (`VEX.256.66.0F.WIG FA /r`).
    pub fn vpsubd_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), true, 1);
        self.emit_u8(0xFA);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vpmulld ymm_dst, ymm_a, ymm_b` (`VEX.256.66.0F38.WIG 40 /r`).
    pub fn vpmulld_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 2, false, a.code(), true, 1);
        self.emit_u8(0x40);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vpmaxsd ymm_dst, ymm_a, ymm_b` (`VEX.256.66.0F38.WIG 3D /r`).
    pub fn vpmaxsd_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 2, false, a.code(), true, 1);
        self.emit_u8(0x3D);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vpminsd ymm_dst, ymm_a, ymm_b` (`VEX.256.66.0F38.WIG 39 /r`).
    pub fn vpminsd_ymm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 2, false, a.code(), true, 1);
        self.emit_u8(0x39);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vcvtdq2ps ymm_dst, ymm_src` (`VEX.256.0F.WIG 5B /r`).
    pub fn vcvtdq2ps_ymm(&mut self, dst: Ymm, src: Ymm) {
        self.emit_vex(dst.hi(), 0, src.hi(), 1, false, 0, true, 0);
        self.emit_u8(0x5B);
        self.emit_modrm_rr(dst.low3(), src.low3());
    }

    /// `vextracti128 xmm_dst, ymm_src, imm8` (`VEX.256.66.0F3A.W0 39 /r ib`).
    ///
    /// Note: `src_ymm` is encoded in ModRM.reg and `dst_xmm` in ModRM.rm (`MR` encoding).
    pub fn vextracti128(&mut self, dst_xmm: Ymm, src_ymm: Ymm, imm8: u8) {
        self.emit_vex(src_ymm.hi(), 0, dst_xmm.hi(), 3, false, 0, true, 1);
        self.emit_u8(0x39);
        self.emit_modrm_rr(src_ymm.low3(), dst_xmm.low3());
        self.emit_u8(imm8);
    }

    /// `vpaddd xmm_dst, xmm_a, xmm_b` (`VEX.128.66.0F.WIG FE /r`).
    pub fn vpaddd_xmm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 1, false, a.code(), false, 1);
        self.emit_u8(0xFE);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vphaddd xmm_dst, xmm_a, xmm_b` (`VEX.128.66.0F38.WIG 02 /r`).
    pub fn vphaddd_xmm(&mut self, dst: Ymm, a: Ymm, b: Ymm) {
        self.emit_vex(dst.hi(), 0, b.hi(), 2, false, a.code(), false, 1);
        self.emit_u8(0x02);
        self.emit_modrm_rr(dst.low3(), b.low3());
    }

    /// `vmovd gpr32_dst, xmm_src` (`VEX.128.66.0F.W0 7E /r`).
    ///
    /// Note: `src_xmm` is encoded in ModRM.reg and `dst_gpr` in ModRM.rm (`MR` encoding).
    pub fn vmovd_gpr_xmm(&mut self, dst_gpr: Gpr, src_xmm: Ymm) {
        self.emit_vex(src_xmm.hi(), 0, dst_gpr.hi(), 1, false, 0, false, 1);
        self.emit_u8(0x7E);
        self.emit_modrm_rr(src_xmm.low3(), dst_gpr.low3());
    }

    /// `vzeroupper` (`C5 F8 77`).
    pub fn vzeroupper(&mut self) {
        self.code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    // -------------------------------------------------------------------------
    // Stack Spill Helpers
    // -------------------------------------------------------------------------

    /// Load a spilled 64-bit GPR from `[rsp + disp]`.
    pub fn load_spill_gpr(&mut self, dst: Gpr, disp: i32) {
        self.mov_rm(dst, Mem::base_disp(Gpr::Rsp, disp));
    }

    /// Store a spilled 64-bit GPR to `[rsp + disp]`.
    pub fn store_spill_gpr(&mut self, disp: i32, src: Gpr) {
        self.mov_mr(Mem::base_disp(Gpr::Rsp, disp), src);
    }

    /// Load a spilled 256-bit YMM register from `[rsp + disp]`.
    pub fn load_spill_ymm(&mut self, dst: Ymm, disp: i32) {
        self.vmovups_ymm_rm(dst, Mem::base_disp(Gpr::Rsp, disp));
    }

    /// Store a spilled 256-bit YMM register to `[rsp + disp]`.
    pub fn store_spill_ymm(&mut self, disp: i32, src: Ymm) {
        self.vmovups_ymm_mr(Mem::base_disp(Gpr::Rsp, disp), src);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_vfmadd231ps() {
        let mut a = Assembler::new();
        // vfmadd231ps ymm0, ymm1, ymm2 -> C4 E2 75 B8 C2
        a.vfmadd231ps_ymm(Ymm::Ymm0, Ymm::Ymm1, Ymm::Ymm2);
        // vfmadd231ps ymm8, ymm9, ymm10 -> C4 42 35 B8 C2
        // ~R=0, ~X=1, ~B=0, map=2 -> 0x42; W=0, ~vvvv=6 (0110), L=1, pp=1 -> 0x35
        a.vfmadd231ps_ymm(Ymm::Ymm8, Ymm::Ymm9, Ymm::Ymm10);
        assert_eq!(
            a.finish(),
            vec![0xC4, 0xE2, 0x75, 0xB8, 0xC2, 0xC4, 0x42, 0x35, 0xB8, 0xC2]
        );
    }

    #[test]
    fn encode_vblendvps() {
        let mut a = Assembler::new();
        // vblendvps ymm0, ymm1, ymm2, ymm3 -> C4 E3 75 4A C2 30
        a.vblendvps_ymm(Ymm::Ymm0, Ymm::Ymm1, Ymm::Ymm2, Ymm::Ymm3);
        // vblendvps xmm4, xmm5, xmm12, xmm15 -> C4 C3 51 4A E4 F0
        // ~R=1, ~X=1, ~B=0, map=3 -> 0xC3; W=0, ~vvvv=10(1010), L=0, pp=1 -> 0x51; ModRM=11_100_100=E4; imm8=0xF0
        a.vblendvps_xmm(Ymm::Ymm4, Ymm::Ymm5, Ymm::Ymm12, Ymm::Ymm15);
        assert_eq!(
            a.finish(),
            vec![
                0xC4, 0xE3, 0x75, 0x4A, 0xC2, 0x30,
                0xC4, 0xC3, 0x51, 0x4A, 0xE4, 0xF0,
            ]
        );
    }

    #[test]
    fn encode_vbroadcastss_and_vmovntps() {
        let mut a = Assembler::new();
        // vbroadcastss ymm0, xmm1 -> C4 E2 7D 18 C1
        a.vbroadcastss_ymm_xmm(Ymm::Ymm0, Ymm::Ymm1);
        // vmovntps [rdi], ymm0 -> C5 FC 2B 07
        a.vmovntps_ymm_mr(Mem::base(Gpr::Rdi), Ymm::Ymm0);
        // vmovntps [r8 + r9*4 + 32], ymm10 -> C4 01 7C 2B 54 88 20
        // ~R=0, ~X=0, ~B=0, map=1 -> 0x01; W=0, ~vvvv=15, L=1, pp=0 -> 0x7C
        // ModRM: mod=01, reg=2(ymm10), rm=4(SIB) -> 0x54
        // SIB: ss=10(4), idx=1(r9), base=0(r8) -> 0x88; disp8=0x20
        a.vmovntps_ymm_mr(Mem::sib(Gpr::R8, Gpr::R9, 4, 32), Ymm::Ymm10);
        assert_eq!(
            a.finish(),
            vec![
                0xC4, 0xE2, 0x7D, 0x18, 0xC1,
                0xC5, 0xFC, 0x2B, 0x07,
                0xC4, 0x01, 0x7C, 0x2B, 0x54, 0x88, 0x20,
            ]
        );
    }

    #[test]
    fn encode_vextractf128_and_vhaddps() {
        let mut a = Assembler::new();
        // vextractf128 xmm1, ymm2, 1 -> C4 E3 7D 19 D1 01
        a.vextractf128(Ymm::Ymm1, Ymm::Ymm2, 1);
        // vextractf128 xmm9, ymm10, 1 -> C4 43 7D 19 D1 01
        // src=ymm10 (R=1 -> ~R=0), dst=xmm9 (B=1 -> ~B=0), ~X=1, map=3 -> 0x43
        a.vextractf128(Ymm::Ymm9, Ymm::Ymm10, 1);
        // vhaddps xmm0, xmm0, xmm0 -> C5 FB 7C C0
        a.vhaddps_xmm(Ymm::Ymm0, Ymm::Ymm0, Ymm::Ymm0);
        a.vzeroupper();
        assert_eq!(
            a.finish(),
            vec![
                0xC4, 0xE3, 0x7D, 0x19, 0xD1, 0x01,
                0xC4, 0x43, 0x7D, 0x19, 0xD1, 0x01,
                0xC5, 0xFB, 0x7C, 0xC0,
                0xC5, 0xF8, 0x77,
            ]
        );
    }

    #[test]
    fn encode_cmovg_and_prefetcht0() {
        let mut a = Assembler::new();
        // cmovg rax, rcx -> 48 0F 4F C1
        a.cmovcc_rr(Cond::G, Gpr::Rax, Gpr::Rcx);
        // prefetcht0 [rdi + 0x100] -> 0F 18 8F 00 01 00 00
        a.prefetch_t0(Mem::base_disp(Gpr::Rdi, 0x100));
        // prefetchnta [r12] -> 41 0F 18 04 24
        a.prefetch_nta(Mem::base(Gpr::R12));
        assert_eq!(
            a.finish(),
            vec![
                0x48, 0x0F, 0x4F, 0xC1,
                0x0F, 0x18, 0x8F, 0x00, 0x01, 0x00, 0x00,
                0x41, 0x0F, 0x18, 0x04, 0x24,
            ]
        );
    }

    #[test]
    fn encode_sib_edge_cases_r12_r13_rsp_rbp() {
        let mut a = Assembler::new();
        // mov rax, [r12] -> 49 8B 04 24 (r12 needs SIB with no-index=0b100)
        a.mov_rm(Gpr::Rax, Mem::base(Gpr::R12));
        // mov rax, [r13] -> 49 8B 45 00 (r13 with disp=0 needs mod=01, disp8=0)
        a.mov_rm(Gpr::Rax, Mem::base(Gpr::R13));
        // mov rax, [rbp] -> 48 8B 45 00
        a.mov_rm(Gpr::Rax, Mem::base(Gpr::Rbp));
        // mov rax, [rsp + 16] -> 48 8B 44 24 10
        a.mov_rm(Gpr::Rax, Mem::base_disp(Gpr::Rsp, 16));
        // mov rax, [r13 + r12*8] -> 4B 8B 44 E5 00
        // REX: W=1, R=0, X=1(r12), B=1(r13) -> 0x4B
        // ModRM: mod=01 (r13 base disp=0), reg=0, rm=4(SIB) -> 0x44
        // SIB: ss=11(8), idx=4(r12 low3), base=5(r13 low3) -> 0xE5; disp8=0x00
        a.mov_rm(Gpr::Rax, Mem::sib(Gpr::R13, Gpr::R12, 8, 0));
        assert_eq!(
            a.finish(),
            vec![
                0x49, 0x8B, 0x04, 0x24,
                0x49, 0x8B, 0x45, 0x00,
                0x48, 0x8B, 0x45, 0x00,
                0x48, 0x8B, 0x44, 0x24, 0x10,
                0x4B, 0x8B, 0x44, 0xE5, 0x00,
            ]
        );
    }

    #[test]
    fn encode_labels_and_alignment() {
        let mut a = Assembler::new();
        let loop_hdr = a.create_label();
        let exit = a.create_label();

        a.jmp(exit); // 5 bytes (offsets 0..5)
        a.align_code(16); // 11 bytes of canonical NOPs -> offset 16
        assert_eq!(a.offset(), 16);
        a.bind_label(loop_hdr);
        a.jcc(Cond::Ne, loop_hdr); // 6 bytes (offsets 16..22), rel32 = 16 - 22 = -6
        a.bind_label(exit);
        a.ret();

        let code = a.finish();
        assert_eq!(code.len(), 23);
        // jmp exit: target=22, next_rip=5 => rel32 = 17
        assert_eq!(&code[0..5], &[0xE9, 17, 0, 0, 0]);
        // jne loop_hdr: target=16, next_rip=22 => rel32 = -6
        assert_eq!(&code[16..22], &[0x0F, 0x85, 0xFA, 0xFF, 0xFF, 0xFF]);
        assert_eq!(code[22], 0xC3);
    }

    #[test]
    fn encode_sfence_popcnt_tzcnt() {
        let mut a = Assembler::new();
        // sfence -> 0F AE F8
        a.sfence();
        // popcnt rax, rcx -> F3 48 0F B8 C1
        a.popcnt_rr(Gpr::Rax, Gpr::Rcx);
        // popcnt r8, r9 -> F3 4D 0F B8 C1
        a.popcnt_rr(Gpr::R8, Gpr::R9);
        // tzcnt rax, rcx -> F3 48 0F BC C1
        a.tzcnt_rr(Gpr::Rax, Gpr::Rcx);
        // tzcnt r10, r11 -> F3 4D 0F BC D3
        a.tzcnt_rr(Gpr::R10, Gpr::R11);
        assert_eq!(
            a.finish(),
            vec![
                0x0F, 0xAE, 0xF8,
                0xF3, 0x48, 0x0F, 0xB8, 0xC1,
                0xF3, 0x4D, 0x0F, 0xB8, 0xC1,
                0xF3, 0x48, 0x0F, 0xBC, 0xC1,
                0xF3, 0x4D, 0x0F, 0xBC, 0xD3,
            ]
        );
    }

    #[test]
    fn encode_mov_mr8_rex_handling() {
        let mut a = Assembler::new();
        // mov byte ptr [rdi], al -> 88 07 (no REX needed for Rax..Rbx)
        a.mov_mr8(Mem::base(Gpr::Rdi), Gpr::Rax);
        // mov byte ptr [rdi], sil -> 40 88 37 (bare REX 0x40 required so sil != dh)
        a.mov_mr8(Mem::base(Gpr::Rdi), Gpr::Rsi);
        // mov byte ptr [rdi], r8b -> 44 88 07 (REX.R=1)
        a.mov_mr8(Mem::base(Gpr::Rdi), Gpr::R8);
        assert_eq!(
            a.finish(),
            vec![
                0x88, 0x07,
                0x40, 0x88, 0x37,
                0x44, 0x88, 0x07,
            ]
        );
    }

    #[test]
    fn encode_f16c_and_avx2_int_perm() {
        let mut a = Assembler::new();
        // vcvtph2ps ymm0, [rdi] -> C4 E2 7D 13 07
        a.vcvtph2ps_ymm_rm(Ymm::Ymm0, Mem::base(Gpr::Rdi));
        // vcvtph2ps ymm8, [r9 + 16] -> C4 42 7D 13 41 10
        a.vcvtph2ps_ymm_rm(Ymm::Ymm8, Mem::base_disp(Gpr::R9, 16));
        // vpmovzxbd ymm2, [rsi] -> C4 E2 7D 31 16
        a.vpmovzxbd_ymm_rm(Ymm::Ymm2, Mem::base(Gpr::Rsi));
        // vpermps ymm0, ymm1, ymm2 -> C4 E2 75 16 C2
        a.vpermps_ymm(Ymm::Ymm0, Ymm::Ymm1, Ymm::Ymm2);
        // vpmulld ymm3, ymm4, ymm5 -> C4 E2 5D 40 DD
        a.vpmulld_ymm(Ymm::Ymm3, Ymm::Ymm4, Ymm::Ymm5);
        // vextracti128 xmm1, ymm2, 1 -> C4 E3 7D 39 D1 01
        a.vextracti128(Ymm::Ymm1, Ymm::Ymm2, 1);
        // vextracti128 xmm9, ymm10, 1 -> C4 43 7D 39 D1 01
        a.vextracti128(Ymm::Ymm9, Ymm::Ymm10, 1);
        // vmovd eax, xmm0 -> C5 F9 7E C0
        a.vmovd_gpr_xmm(Gpr::Rax, Ymm::Ymm0);
        // vmovd r8d, xmm9 -> C4 41 79 7E C8
        a.vmovd_gpr_xmm(Gpr::R8, Ymm::Ymm9);
        assert_eq!(
            a.finish(),
            vec![
                0xC4, 0xE2, 0x7D, 0x13, 0x07,
                0xC4, 0x42, 0x7D, 0x13, 0x41, 0x10,
                0xC4, 0xE2, 0x7D, 0x31, 0x16,
                0xC4, 0xE2, 0x75, 0x16, 0xC2,
                0xC4, 0xE2, 0x5D, 0x40, 0xDD,
                0xC4, 0xE3, 0x7D, 0x39, 0xD1, 0x01,
                0xC4, 0x43, 0x7D, 0x39, 0xD1, 0x01,
                0xC5, 0xF9, 0x7E, 0xC0,
                0xC4, 0x41, 0x79, 0x7E, 0xC8,
            ]
        );
    }
}
