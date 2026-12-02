use std::borrow::{Borrow, BorrowMut};

use openvm_circuit::{
    arch::*,
    system::memory::{online::TracingMemory, MemoryAuxColsFactory},
};
use openvm_circuit_primitives::{
    is_less_than::{IsLessThanIo, IsLtSubAir, LessThanAuxCols},
    var_range::{SharedVariableRangeCheckerChip, VariableRangeCheckerBus},
    AlignedBytesBorrow, ColumnsAir, StructReflection, StructReflectionHelper, SubAir,
    TraceSubRowGenerator,
};
use openvm_circuit_primitives_derive::AlignedBorrow;
use openvm_instructions::{instruction::Instruction, program::DEFAULT_PC_STEP, LocalOpcode};
use openvm_rv32f_guest::RoundingMode;
use openvm_rv32f_transpiler::FpOpcode;
use openvm_stark_backend::{
    interaction::InteractionBuilder,
    p3_air::{AirBuilder, BaseAir},
    p3_field::{Field, PrimeCharacteristicRing, PrimeField32},
    BaseAirWithPublicValues,
};

use crate::fp_shift::{run_shrn, ShrnCols, ShrnGadget, SHLIMB_BITS};

/// Number of `lt_decomp` limbs for the 8-bit exponent comparison.
/// Warning: requires `8.div_ceil(range_max_bits) = LT_AUX_LEN`.
pub const LT_AUX_LEN: usize = 1;

/// IEEE 754 / RISC-V FCVT.W.S: convert f32 to i32 under `mode`.
///
/// Per the RISC-V unprivileged ISA ("Domains of float-to-integer conversions
/// and behavior for invalid inputs"): a NaN input gives 2^31 − 1 (as does +inf);
/// an out-of-range result is clipped to the nearest value, i.e. i32::MIN for
/// everything below −2^31 (including −inf) and i32::MAX above i32::MAX.
pub fn fcvt_w_s(bits: u32, mode: RoundingMode) -> u32 {
    fcvt_f2i_result(bits, false, mode)
}

/// IEEE 754 / RISC-V FCVT.WU.S: convert f32 to u32 under `mode`.
///
/// NaN and +inf give 2^32 − 1; anything that rounds to ≤ 0 gives 0.
pub fn fcvt_wu_s(bits: u32, mode: RoundingMode) -> u32 {
    fcvt_f2i_result(bits, true, mode)
}

/// Reference semantics of `fcvt.w.s` (`is_wu = false`) / `fcvt.wu.s`
/// (`is_wu = true`) under the static rounding mode `mode`.
///
/// The rounded integer is computed exactly through `f64`: every f32 is exactly
/// representable in f64, every f32 with |x| ≥ 2^23 is already an integer, and
/// the f64 integer-rounding primitives are exact for the remaining range, so
/// this is a faithful model of IEEE 754 rounding to an integer value.
pub fn fcvt_f2i_result(bits: u32, is_wu: bool, mode: RoundingMode) -> u32 {
    let f = f32::from_bits(bits);
    if f.is_nan() {
        return if is_wu { u32::MAX } else { i32::MAX as u32 };
    }
    let x = f as f64;
    let r = match mode {
        RoundingMode::Rne => x.round_ties_even(),
        RoundingMode::Rtz => x.trunc(),
        RoundingMode::Rdn => x.floor(),
        RoundingMode::Rup => x.ceil(),
        RoundingMode::Rmm => x.round(),
    };
    if is_wu {
        if r <= 0.0 {
            0
        } else if r >= 4294967296.0 {
            u32::MAX
        } else {
            r as u32
        }
    } else if r >= 2147483648.0 {
        i32::MAX as u32
    } else if r < -2147483648.0 {
        i32::MIN as u32
    } else {
        (r as i32) as u32
    }
}

#[repr(C)]
#[derive(AlignedBorrow, StructReflection, Debug)]
pub struct FcvtF2ICoreCols<T> {
    pub a: [T; 4],

    // === Decomposition of input a ===
    pub a_sign: T,
    pub a_exp_lo: T,
    pub a_mant2: T,
    pub a_hi: T,

    // === Classification ===
    pub a_exp_max_inv: T,
    pub a_mant_sum_inv: T,
    pub a_exp_is_max: T,
    pub a_mant_is_zero: T,
    pub a_nan: T,
    pub a_inf: T,
    pub a_exp_zero_inv: T,
    pub a_exp_is_zero: T, // exp == 0 (zero or subnormal, i.e. |a| < 2^-126)
    pub eq_126_inv: T,
    pub eq_126: T, // exp == 126 (|a| in [0.5, 1))

    // === Saturation: sat = (exp >= 158) for .w, (exp >= 159) for .wu ===
    pub lt_aux: LessThanAuxCols<T, LT_AUX_LEN>,
    pub lt_158: T, // exp < 158
    pub eq_158_inv: T,
    pub eq_158: T, // exp == 158
    pub sat: T,

    // === Result selection ===
    pub special: T,     // nan | inf | sat
    pub inf_sat: T,     // (inf | sat) && !nan
    pub neg_zero_wu: T, // wu_flag && a_sign (negative inputs convert to 0 for .wu)
    pub zero_res: T,    // neg_zero_wu && !special
    pub sel_wit: T,     // !special && !neg_zero_wu (the in-range rounding path)
    pub wit: [T; 4],
    pub ws_flag: T,
    pub wu_flag: T,

    // === Rounding mode (one-hot when valid; rtz_flag is the plain FCVT_W[U]_S) ===
    pub rtz_flag: T,
    pub rne_flag: T,
    pub rdn_flag: T,
    pub rup_flag: T,
    pub rmm_flag: T,

    // === In-range rounding: wit = round_to_int(value) ===
    pub lt_aux2: LessThanAuxCols<T, LT_AUX_LEN>, // for lt_127 = (exp < 127)
    pub lt_127: T,
    pub s_shift: T, // sel_wit AND exp >= 127 (the truncating shift runs)
    pub s_small: T, // sel_wit AND exp < 127 (|value| < 1: classified, no shift)
    pub shift: T,
    pub shrn: ShrnCols<T, 4>, // magnitude = (sig << 8) >> (158 - exp); guard/sticky = lost fraction
    pub y0_high7: T,          // shrn.y[0] >> 1 (pins lsb to bit 0 of the truncation)
    pub lsb: T,               // bit 0 of trunc(|value|) (RNE tie-breaker)
    pub inexact: T,           // frac != 0 (guard || sticky)
    pub rne_round: T,         // RNE decision on the fraction: guard && (sticky || lsb)
    pub round_up: T,          // |wit| = trunc(|value|) + round_up
    pub negate: T,            // ws_flag AND a_sign (two's-complement for negative .w)
    pub carry: [T; 4],        // byte carry (|wit| = y + round_up) / borrow (wit = -|wit|) chain

    pub result: [T; 4],
    pub is_valid: T,
}

#[derive(Copy, Clone, Debug, derive_new::new, ColumnsAir)]
#[columns_via(FcvtF2ICoreCols<u8>)]
pub struct FcvtF2ICoreAir {
    pub range_bus: VariableRangeCheckerBus,
    pub offset: usize,
}

impl<F: Field> BaseAir<F> for FcvtF2ICoreAir {
    fn width(&self) -> usize {
        FcvtF2ICoreCols::<F>::width()
    }
}
impl<F: Field> BaseAirWithPublicValues<F> for FcvtF2ICoreAir {}

impl<AB, I> VmCoreAir<AB, I> for FcvtF2ICoreAir
where
    AB: InteractionBuilder,
    I: VmAdapterInterface<AB::Expr>,
    I::Reads: From<[[AB::Expr; 4]; 1]>,
    I::Writes: From<[[AB::Expr; 4]; 1]>,
    I::ProcessedInstruction: From<MinimalInstruction<AB::Expr>>,
{
    fn eval(
        &self,
        builder: &mut AB,
        local_core: &[AB::Var],
        _from_pc: AB::Var,
    ) -> AdapterAirContext<AB::Expr, I> {
        let cols: &FcvtF2ICoreCols<AB::Var> = local_core.borrow();

        let f2: AB::F = AB::F::from_u32(2);
        let f126: AB::F = AB::F::from_u32(126);
        let f127: AB::F = AB::F::from_u32(127);
        let f128: AB::F = AB::F::from_u32(128);
        let f158: AB::F = AB::F::from_u32(158);
        let f255: AB::F = AB::F::from_u32(255);
        let one = AB::Expr::ONE;

        // ── Booleanity ───────────────────────────────────────────────────
        builder.assert_bool(cols.is_valid);
        builder.assert_bool(cols.a_sign);
        builder.assert_bool(cols.a_exp_lo);
        builder.assert_bool(cols.a_exp_is_max);
        builder.assert_bool(cols.a_mant_is_zero);
        builder.assert_bool(cols.a_exp_is_zero);
        builder.assert_bool(cols.eq_126);
        builder.assert_bool(cols.a_nan);
        builder.assert_bool(cols.a_inf);
        builder.assert_bool(cols.eq_158);
        builder.assert_bool(cols.sat);
        builder.assert_bool(cols.special);
        builder.assert_bool(cols.inf_sat);
        builder.assert_bool(cols.neg_zero_wu);
        builder.assert_bool(cols.zero_res);
        builder.assert_bool(cols.sel_wit);
        builder.assert_bool(cols.ws_flag);
        builder.assert_bool(cols.wu_flag);
        for m in [
            cols.rtz_flag,
            cols.rne_flag,
            cols.rdn_flag,
            cols.rup_flag,
            cols.rmm_flag,
        ] {
            builder.assert_bool(m);
        }

        // Exactly one opcode flag of each group when valid
        builder
            .when(cols.is_valid)
            .assert_one(cols.ws_flag + cols.wu_flag);
        builder.when(cols.is_valid).assert_one(
            cols.rtz_flag + cols.rne_flag + cols.rdn_flag + cols.rup_flag + cols.rmm_flag,
        );

        // ── Byte decomposition ───────────────────────────────────────────
        builder.assert_eq(cols.a[2], cols.a_mant2 + cols.a_exp_lo * f128);
        builder.assert_eq(cols.a[3], cols.a_hi + cols.a_sign * f128);
        // Pin the decomposition: the 7-bit pieces must be range-checked, or
        // exp_lo / sign are free field choices (classification re-routing).
        for v in [cols.a_mant2, cols.a_hi] {
            self.range_bus
                .range_check(v.into(), 7)
                .eval(builder, cols.is_valid.into());
        }

        // Range check input bytes (bounds exp and mantissa sums) and the
        // in-range result witness.
        for i in 0..4 {
            self.range_bus
                .range_check(cols.a[i].into(), 8)
                .eval(builder, cols.is_valid.into());
            self.range_bus
                .range_check(cols.wit[i].into(), 8)
                .eval(builder, cols.is_valid.into());
        }

        // ── Classification ───────────────────────────────────────────────
        let a_exp = cols.a_exp_lo + cols.a_hi * f2;
        let a_exp_max_delta = AB::Expr::from(f255) - a_exp.clone();
        builder.when(cols.is_valid).assert_eq(
            cols.a_exp_is_max,
            one.clone() - a_exp_max_delta.clone() * cols.a_exp_max_inv,
        );
        builder.assert_zero(a_exp_max_delta * cols.a_exp_is_max);
        // a_exp_is_zero = (exp == 0), via the inverse of the (nonzero) exponent.
        builder.when(cols.is_valid).assert_eq(
            cols.a_exp_is_zero,
            one.clone() - a_exp.clone() * cols.a_exp_zero_inv,
        );
        builder.assert_zero(a_exp.clone() * cols.a_exp_is_zero);
        // eq_126 = (exp == 126)
        let exp_126_delta = a_exp.clone() - AB::Expr::from(f126);
        builder.when(cols.is_valid).assert_eq(
            cols.eq_126,
            one.clone() - exp_126_delta.clone() * cols.eq_126_inv,
        );
        builder.assert_zero(exp_126_delta * cols.eq_126);
        let a_mant_sum = cols.a[0] + cols.a[1] + cols.a_mant2;
        builder.when(cols.is_valid).assert_eq(
            cols.a_mant_is_zero,
            one.clone() - a_mant_sum.clone() * cols.a_mant_sum_inv,
        );
        builder.assert_zero(a_mant_sum * cols.a_mant_is_zero);
        builder.assert_eq(
            cols.a_nan,
            cols.a_exp_is_max * (one.clone() - cols.a_mant_is_zero),
        );
        builder.assert_eq(cols.a_inf, cols.a_exp_is_max * cols.a_mant_is_zero);

        // ── Saturation ───────────────────────────────────────────────────
        // lt_158 = (exp < 158) via the range-checked less-than gadget.
        let lt_air = IsLtSubAir::new(self.range_bus, 8);
        let io = IsLessThanIo::new(
            a_exp.clone(),
            AB::Expr::from(f158),
            cols.lt_158.into(),
            cols.is_valid.into(),
        );
        lt_air.eval(builder, (io, &cols.lt_aux.lower_decomp));
        // eq_158 = (exp == 158)
        let exp_158_delta = a_exp - AB::Expr::from(f158);
        builder.when(cols.is_valid).assert_eq(
            cols.eq_158,
            one.clone() - exp_158_delta.clone() * cols.eq_158_inv,
        );
        builder.assert_zero(exp_158_delta * cols.eq_158);
        // .w saturates when exp >= 158; .wu saturates when exp >= 159.
        // For .wu, exp == 158 is still in range (values < 2^32).
        builder.when(cols.is_valid).assert_eq(
            cols.sat,
            one.clone() - cols.lt_158 - cols.wu_flag * cols.eq_158,
        );

        // ── Result selection ─────────────────────────────────────────────
        // The special classes are rounding-mode independent: NaN and +inf give
        // max, -inf and out-of-range magnitudes clip to min/max (and the only
        // representable f32 in [2^31, 2^32) that is in range for .w, -2^31,
        // clips to i32::MIN which is its own value). Rounding can never push
        // an in-range f32 out of range: every f32 with |x| >= 2^23 is already
        // an integer, so the rounding step (+1 at most) only happens for
        // |x| < 2^23.
        builder.assert_eq(
            cols.special,
            one.clone()
                - (one.clone() - cols.a_nan)
                    * (one.clone() - cols.a_inf)
                    * (one.clone() - cols.sat),
        );
        builder.assert_eq(
            cols.inf_sat,
            (one.clone() - cols.a_nan)
                * (one.clone() - (one.clone() - cols.a_inf) * (one.clone() - cols.sat)),
        );
        builder.assert_eq(cols.neg_zero_wu, cols.wu_flag * cols.a_sign);
        builder.assert_eq(
            cols.zero_res,
            cols.neg_zero_wu * (one.clone() - cols.special),
        );
        builder.assert_eq(
            cols.sel_wit,
            (one.clone() - cols.special)
                * (one.clone() - cols.neg_zero_wu)
                * (cols.ws_flag + cols.wu_flag),
        );

        // max = i32::MAX (.w) or u32::MAX (.wu); min = i32::MIN (.w) or 0 (.wu)
        let max3: AB::Expr = AB::Expr::from(f127) + cols.wu_flag * AB::F::from_u32(128);
        let min3: AB::Expr = (one.clone() - cols.wu_flag) * AB::F::from_u32(128);
        for i in 0..4 {
            let (max_i, min_i) = if i == 3 {
                (max3.clone(), min3.clone())
            } else {
                (AB::Expr::from(f255), AB::Expr::ZERO)
            };
            // NaN converts to max.
            builder
                .when(cols.a_nan)
                .assert_eq(cols.result[i], max_i.clone());
            // Inf / saturation: sign ? min : max.
            builder.when(cols.inf_sat).assert_eq(
                cols.result[i],
                cols.a_sign * min_i + (one.clone() - cols.a_sign) * max_i,
            );
            // Negative inputs convert to 0 for .wu.
            builder.when(cols.zero_res).assert_zero(cols.result[i]);
            // In-range: wit is constrained to the rounded integer by
            // eval_in_range; result mirrors wit.
            builder
                .when(cols.sel_wit)
                .assert_eq(cols.result[i], cols.wit[i]);
        }

        // ── In-range rounding: wit = round_to_int(value) ─────────────────
        self.eval_in_range(builder, cols);

        // opcode = FCVT_W_S + wu + 2 * (mode index), mode order RTZ, RNE, RDN, RUP, RMM.
        let f2i = cols.ws_flag + cols.wu_flag;
        let mode_idx = cols.rne_flag
            + AB::Expr::from(f2) * cols.rdn_flag
            + AB::Expr::from_usize(3) * cols.rup_flag
            + AB::Expr::from_usize(4) * cols.rmm_flag;
        let expected_opcode = cols.ws_flag * AB::F::from_u32(FpOpcode::FCVT_W_S as u32)
            + cols.wu_flag * AB::F::from_u32(FpOpcode::FCVT_WU_S as u32)
            + f2i * AB::Expr::from(f2) * mode_idx
            + AB::F::from_usize(self.offset);

        AdapterAirContext {
            to_pc: None,
            reads: [cols.a.map(Into::into)].into(),
            writes: [cols.result.map(Into::into)].into(),
            instruction: MinimalInstruction {
                is_valid: cols.is_valid.into(),
                opcode: expected_opcode,
            }
            .into(),
        }
    }

    fn start_offset(&self) -> usize {
        self.offset
    }
}

impl FcvtF2ICoreAir {
    /// Constrain the in-range integer witness `wit` to equal `round(value)`
    /// under the row's rounding mode.
    ///
    /// Writing `t = trunc(|value|)` and `frac = |value| - t` (so `0 <= frac < 1`),
    /// the result magnitude is `t + round_up` with
    ///
    /// | mode | round_up                             |
    /// |------|--------------------------------------|
    /// | RTZ  | 0                                    |
    /// | RNE  | frac > 1/2 or (frac == 1/2 and t odd) |
    /// | RMM  | frac >= 1/2                          |
    /// | RDN  | value < 0 and frac != 0              |
    /// | RUP  | value > 0 and frac != 0              |
    ///
    /// `frac` is described by two bits: `guard` (frac >= 1/2) and `sticky`
    /// (frac - 1/2 != 0, i.e. frac is not exactly 0 or 1/2). For `.w` with
    /// `a_sign`, `wit` is the two's-complement negation of the magnitude; for
    /// `.wu` (and positive `.w`) `wit` equals it. `.wu` rows always have
    /// `a_sign = 0` here (negatives take the `zero_res` path).
    ///
    /// Two input classes feed `t`, `guard`, `sticky`:
    /// - `s_shift` (exp >= 127, so |value| >= 1): the `ShrnGadget` computes
    ///   `t = (sig << 8) >> (158 - exp)` with its lost-bit `guard`/`sticky`.
    /// - `sel_wit & !s_shift` (|value| < 1, incl. zero and subnormals): `t = 0`,
    ///   `guard = (exp == 126)` and `sticky` from the exponent/mantissa
    ///   classes (exactly 1/2 iff exp == 126 and mant == 0).
    fn eval_in_range<AB: InteractionBuilder>(
        &self,
        builder: &mut AB,
        cols: &FcvtF2ICoreCols<AB::Var>,
    ) {
        let f2: AB::F = AB::F::from_u32(2);
        let f127: AB::F = AB::F::from_u32(127);
        let f128: AB::F = AB::F::from_u32(128);
        let f158: AB::F = AB::F::from_u32(158);
        let f255: AB::F = AB::F::from_u32(255);
        let f256: AB::F = AB::F::from_u32(1 << SHLIMB_BITS);
        let one = AB::Expr::ONE;

        let a_exp = cols.a_exp_lo + cols.a_hi * f2;

        // lt_127 = (a_exp < 127).
        let lt_air = IsLtSubAir::new(self.range_bus, 8);
        let io = IsLessThanIo::new(
            a_exp.clone(),
            AB::Expr::from(f127),
            cols.lt_127.into(),
            cols.is_valid.into(),
        );
        lt_air.eval(builder, (io, &cols.lt_aux2.lower_decomp));
        builder.assert_bool(cols.lt_127);

        // s_shift = sel_wit AND (exp >= 127). For these rows the input is normal
        // (exp in [127, 158] ⊂ [1, 254], since sat excludes exp >= 158 for .w and
        // exp >= 159 for .wu).
        builder.assert_eq(cols.s_shift, cols.sel_wit * (one.clone() - cols.lt_127));
        builder.assert_bool(cols.s_shift);
        // s_small = sel_wit AND (exp < 127): the complementary in-range class.
        // A column (not an expression) so that gating with it costs one degree.
        builder
            .when(cols.is_valid)
            .assert_eq(cols.s_small, cols.sel_wit * cols.lt_127);
        builder.assert_bool(cols.s_small);
        let s = cols.sel_wit;
        let s_shift = cols.s_shift;
        let s_small = cols.s_small;

        // x = sig << 8 = [0, a[0], a[1], a_mant2 + 128] (sig = mant | 0x800000).
        // Only constrained when the shift runs; off rows zero-fill the gadget.
        let sig2 = cols.a_mant2 + f128;
        builder.when(s_shift).assert_zero(cols.shrn.x[0]);
        builder.when(s_shift).assert_eq(cols.shrn.x[1], cols.a[0]);
        builder.when(s_shift).assert_eq(cols.shrn.x[2], cols.a[1]);
        builder.when(s_shift).assert_eq(cols.shrn.x[3], sig2);

        // Truncating right shift: magnitude = x >> (158 - exp), shift in [0, 31].
        builder
            .when(s_shift)
            .assert_eq(cols.shift, AB::Expr::from(f158) - a_exp.clone());
        let shrn = ShrnGadget::new(self.range_bus);
        shrn.eval_shrn(builder, &cols.shrn);
        builder.when(s_shift).assert_eq(cols.shrn.shift, cols.shift);
        builder.assert_eq(cols.shrn.enable, s_shift);

        // |value| < 1: the truncation is 0 and the fraction is classified
        // directly from the exponent / mantissa (see the fn docs).
        for i in 0..4 {
            builder.when(s_small).assert_zero(cols.shrn.y[i]);
        }
        builder
            .when(s_small)
            .assert_eq(cols.shrn.guard, cols.eq_126);
        let is_zero = cols.a_exp_is_zero * cols.a_mant_is_zero;
        builder.when(s_small).assert_eq(
            cols.shrn.sticky,
            cols.eq_126 * (one.clone() - cols.a_mant_is_zero)
                + (one.clone() - cols.eq_126) * (one.clone() - is_zero),
        );

        // ── Rounding decision ────────────────────────────────────────────
        // lsb = bit 0 of trunc(|value|); y0_high7 = y[0] >> 1 pins it.
        builder
            .when(s)
            .assert_eq(cols.shrn.y[0], cols.y0_high7 * f2 + cols.lsb);
        builder.assert_bool(cols.lsb);
        self.range_bus
            .range_check(cols.y0_high7.into(), 7)
            .eval(builder, s);
        // The decision is split over intermediate booleans to keep every
        // constraint within the STARK max degree of 4:
        //   inexact    = guard || sticky                       (deg 3 under `s`)
        //   rne_round  = guard && (sticky || lsb)             (deg 4 under `s`)
        //   round_up   = rne * rne_round + rmm * guard
        //                + (rdn * sign + rup * (1 - sign)) * inexact   (deg 4 under `s`)
        builder.when(s).assert_eq(
            cols.inexact,
            cols.shrn.guard + cols.shrn.sticky - cols.shrn.guard * cols.shrn.sticky,
        );
        builder.assert_bool(cols.inexact);
        let sticky_or_lsb = cols.shrn.sticky + cols.lsb - cols.shrn.sticky * cols.lsb;
        builder
            .when(s)
            .assert_eq(cols.rne_round, cols.shrn.guard * sticky_or_lsb);
        builder.assert_bool(cols.rne_round);
        let away = cols.rne_flag * cols.rne_round
            + cols.rmm_flag * cols.shrn.guard
            + cols.rdn_flag * cols.a_sign * cols.inexact
            + cols.rup_flag * (one.clone() - cols.a_sign) * cols.inexact;
        builder.when(s).assert_eq(cols.round_up, away);
        builder.assert_bool(cols.round_up);

        // negate = ws AND a_sign (two's-complement for negative .w).
        builder.assert_eq(cols.negate, cols.ws_flag * cols.a_sign);
        builder.assert_bool(cols.negate);
        for i in 0..4 {
            builder.assert_bool(cols.carry[i]);
        }

        // s && !negate: wit = y + round_up (byte carry chain; carry[3] must be 0).
        builder.when(s * (one.clone() - cols.negate)).assert_eq(
            cols.wit[0] + cols.carry[0] * f256,
            cols.shrn.y[0] + cols.round_up,
        );
        for i in 1..4 {
            builder.when(s * (one.clone() - cols.negate)).assert_eq(
                cols.wit[i] + cols.carry[i] * f256,
                cols.shrn.y[i] + cols.carry[i - 1],
            );
        }
        builder
            .when(s * (one.clone() - cols.negate))
            .assert_zero(cols.carry[3]);

        // s && negate: wit = -(y + round_up) = (255 - y) + (1 - round_up), borrow chain.
        // (round_up = 1 turns the "+ 1" of the complement into "+ 0".)
        builder.when(s * cols.negate).assert_eq(
            cols.wit[0] + cols.carry[0] * f256,
            (AB::Expr::from(f255) - cols.shrn.y[0]) + AB::Expr::ONE - cols.round_up,
        );
        for i in 1..4 {
            builder.when(s * cols.negate).assert_eq(
                cols.wit[i] + cols.carry[i] * f256,
                (AB::Expr::from(f255) - cols.shrn.y[i]) + cols.carry[i - 1],
            );
        }
    }
}

// === Record ===

#[repr(C)]
#[derive(AlignedBytesBorrow, Debug, Clone)]
pub struct FcvtF2ICoreRecord {
    pub a: [u8; 4],
    pub opcode: u8,
}

// === Executor ===

#[derive(Clone, Copy, derive_new::new)]
pub struct FcvtF2IExecutor<A> {
    adapter: A,
    pub offset: usize,
    pub read_as: u32,
    pub write_as: u32,
}

/// `(is_wu, mode)` of an `fcvt.w[u].s` opcode.
pub(crate) fn opcode_info(opcode: FpOpcode) -> Option<(bool, RoundingMode)> {
    opcode.as_fcvt_f2i()
}

impl<A, F, RA> PreflightExecutor<F, RA> for FcvtF2IExecutor<A>
where
    F: PrimeField32,
    A: 'static
        + AdapterTraceExecutor<F, ReadData: Into<[[u8; 4]; 1]>, WriteData: From<[[u8; 4]; 1]>>,
    for<'buf> RA: RecordArena<
        'buf,
        EmptyAdapterCoreLayout<F, A>,
        (A::RecordMut<'buf>, &'buf mut FcvtF2ICoreRecord),
    >,
{
    fn get_opcode_name(&self, opcode: usize) -> String {
        format!("{:?}", FpOpcode::from_usize(opcode - self.offset))
    }

    fn execute(
        &self,
        state: VmStateMut<F, TracingMemory, RA>,
        instruction: &Instruction<F>,
    ) -> Result<(), ExecutionError> {
        let local = instruction.opcode.local_opcode_idx(self.offset);
        let (mut adapter_record, core_record) = state.ctx.alloc(EmptyAdapterCoreLayout::new());
        A::start(*state.pc, state.memory, &mut adapter_record);

        let [a] = self
            .adapter
            .read(state.memory, instruction, &mut adapter_record)
            .into();
        core_record.a = a;
        core_record.opcode = local as u8;

        let (is_wu, mode) =
            opcode_info(FpOpcode::from_usize(local)).ok_or(ExecutionError::Fail {
                pc: *state.pc,
                msg: "fcvt_f2i: opcode is not an fcvt.w[u].s opcode",
            })?;
        let result = fcvt_f2i_result(u32::from_le_bytes(a), is_wu, mode);
        self.adapter.write(
            state.memory,
            instruction,
            [result.to_le_bytes()].into(),
            &mut adapter_record,
        );
        *state.pc = state.pc.wrapping_add(DEFAULT_PC_STEP);
        Ok(())
    }
}

// === Filler ===

pub struct FcvtF2IFiller<A> {
    adapter: A,
    pub offset: usize,
    pub range_checker: SharedVariableRangeCheckerChip,
    pub lt_air: IsLtSubAir,
}

impl<A> FcvtF2IFiller<A> {
    pub fn new(adapter: A, range_checker: SharedVariableRangeCheckerChip, offset: usize) -> Self {
        let lt_air = IsLtSubAir::new(range_checker.bus(), 8);
        Self {
            adapter,
            offset,
            range_checker,
            lt_air,
        }
    }
}

impl<A, F> TraceFiller<F> for FcvtF2IFiller<A>
where
    F: PrimeField32,
    A: 'static + AdapterTraceFiller<F>,
{
    fn fill_trace_row(&self, mem_helper: &MemoryAuxColsFactory<F>, row_slice: &mut [F]) {
        let (adapter_row, mut core_row) = unsafe { row_slice.split_at_mut_unchecked(A::WIDTH) };
        self.adapter.fill_trace_row(mem_helper, adapter_row);
        let record: FcvtF2ICoreRecord = {
            // The shared reference must not outlive this block: the row bytes
            // are handed out as `&mut` columns below (Stacked/Tree Borrows).
            let record: &FcvtF2ICoreRecord = unsafe { get_record_from_slice(&mut core_row, ()) };
            record.clone()
        };
        let core_row: &mut FcvtF2ICoreCols<F> = core_row.borrow_mut();
        let a_bits = u32::from_le_bytes(record.a);
        let (is_wu, mode) = opcode_info(FpOpcode::from_usize(record.opcode as usize)).unwrap();
        fill_fcvt_f2i_witness(
            core_row,
            a_bits,
            is_wu,
            mode,
            &self.range_checker,
            &self.lt_air,
        );
    }
}

/// Builds a full honest witness row for fcvt.w.s / fcvt.wu.s, mirroring the
/// production filler's core-filling logic.
fn fill_fcvt_f2i_witness<F: PrimeField32>(
    core_row: &mut FcvtF2ICoreCols<F>,
    a_bits: u32,
    is_wu: bool,
    mode: RoundingMode,
    range_checker: &SharedVariableRangeCheckerChip,
    lt_air: &IsLtSubAir,
) {
    let result = fcvt_f2i_result(a_bits, is_wu, mode);

    let a_sign = (a_bits >> 31) & 1;
    let a_exp = (a_bits >> 23) & 0xFF;
    let a_mant = a_bits & 0x7FFFFF;

    for i in 0..4 {
        core_row.a[i] = F::from_u32((a_bits >> (i * 8)) & 0xFF);
        core_row.result[i] = F::from_u32((result >> (i * 8)) & 0xFF);
        range_checker.add_count((a_bits >> (i * 8)) & 0xFF, 8);
        range_checker.add_count((result >> (i * 8)) & 0xFF, 8);
    }
    core_row.a_sign = F::from_u32(a_sign);
    core_row.a_exp_lo = F::from_u32(a_exp & 1);
    core_row.a_mant2 = F::from_u32((a_mant >> 16) & 0x7F);
    core_row.a_hi = F::from_u32(a_exp >> 1);
    range_checker.add_count((a_mant >> 16) & 0x7F, 7);
    range_checker.add_count(a_exp >> 1, 7);

    let a_exp_f = F::from_u32(a_exp);
    core_row.a_exp_is_max = F::from_bool(a_exp == 255);
    core_row.a_exp_max_inv = if a_exp != 255 {
        (F::from_u32(255) - a_exp_f)
            .try_inverse()
            .unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };
    core_row.a_exp_is_zero = F::from_bool(a_exp == 0);
    core_row.a_exp_zero_inv = if a_exp != 0 {
        a_exp_f.try_inverse().unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };
    core_row.eq_126 = F::from_bool(a_exp == 126);
    core_row.eq_126_inv = if a_exp != 126 {
        (a_exp_f - F::from_u32(126))
            .try_inverse()
            .unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };
    let a_mant_sum = (a_mant & 0xFF) + ((a_mant >> 8) & 0xFF) + ((a_mant >> 16) & 0x7F);
    core_row.a_mant_is_zero = F::from_bool(a_mant == 0);
    core_row.a_mant_sum_inv = if a_mant != 0 {
        F::from_u32(a_mant_sum).try_inverse().unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };
    let a_nan = a_exp == 255 && a_mant != 0;
    let a_inf = a_exp == 255 && a_mant == 0;
    core_row.a_nan = F::from_bool(a_nan);
    core_row.a_inf = F::from_bool(a_inf);

    // Saturation
    lt_air.generate_subrow(
        (range_checker.as_ref(), a_exp, 158),
        (&mut core_row.lt_aux.lower_decomp, &mut core_row.lt_158),
    );
    let lt_158 = a_exp < 158;
    let eq_158 = a_exp == 158;
    core_row.eq_158 = F::from_bool(eq_158);
    core_row.eq_158_inv = if !eq_158 {
        (a_exp_f - F::from_u32(158))
            .try_inverse()
            .unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };
    let sat = !lt_158 && (!is_wu || !eq_158);
    core_row.sat = F::from_bool(sat);

    let special = a_nan || a_inf || sat;
    let inf_sat = !a_nan && (a_inf || sat);
    let neg_zero_wu = is_wu && a_sign == 1;
    let zero_res = neg_zero_wu && !special;
    let sel_wit = !special && !neg_zero_wu;
    core_row.special = F::from_bool(special);
    core_row.inf_sat = F::from_bool(inf_sat);
    core_row.neg_zero_wu = F::from_bool(neg_zero_wu);
    core_row.zero_res = F::from_bool(zero_res);
    core_row.sel_wit = F::from_bool(sel_wit);
    for i in 0..4 {
        core_row.wit[i] = core_row.result[i];
    }
    core_row.ws_flag = F::from_bool(!is_wu);
    core_row.wu_flag = F::from_bool(is_wu);
    core_row.rtz_flag = F::from_bool(mode == RoundingMode::Rtz);
    core_row.rne_flag = F::from_bool(mode == RoundingMode::Rne);
    core_row.rdn_flag = F::from_bool(mode == RoundingMode::Rdn);
    core_row.rup_flag = F::from_bool(mode == RoundingMode::Rup);
    core_row.rmm_flag = F::from_bool(mode == RoundingMode::Rmm);

    // ── In-range rounding witness ─────────────────────────────────────
    let lt_127 = a_exp < 127;
    lt_air.generate_subrow(
        (range_checker.as_ref(), a_exp, 127),
        (&mut core_row.lt_aux2.lower_decomp, &mut core_row.lt_127),
    );
    core_row.lt_127 = F::from_bool(lt_127);
    let s_shift = sel_wit && !lt_127;
    core_row.s_shift = F::from_bool(s_shift);
    core_row.s_small = F::from_bool(sel_wit && lt_127);
    let negate = !is_wu && a_sign == 1;
    core_row.negate = F::from_bool(negate);

    // (guard, sticky) describe frac = |value| - trunc(|value|).
    let (guard, sticky) = if s_shift {
        // x = sig << 8 = [0, a[0], a[1], a_mant2 + 128]; magnitude = x >> (158-exp).
        let sig: u32 = (a_mant | 0x800000) & 0xFFFFFF;
        let x_val = sig << 8;
        let x: [u32; 4] = [
            x_val & 0xFF,
            (x_val >> 8) & 0xFF,
            (x_val >> 16) & 0xFF,
            (x_val >> 24) & 0xFF,
        ];
        let shift = 158 - a_exp;
        core_row.shift = F::from_u32(shift);
        core_row.shrn = make_shrn_cols::<F>(x, shift as usize, range_checker);
        (
            core_row.shrn.guard.as_canonical_u32() != 0,
            core_row.shrn.sticky.as_canonical_u32() != 0,
        )
    } else if sel_wit {
        // |value| < 1: trunc = 0; frac >= 1/2 iff exp == 126; exactly 1/2 iff
        // additionally mant == 0; frac == 0 iff the input is (±)0.
        core_row.shift = F::ZERO;
        core_row.shrn = ShrnCols::<F, 4>::default();
        let g = a_exp == 126;
        let s = if g {
            a_mant != 0
        } else {
            !(a_exp == 0 && a_mant == 0)
        };
        core_row.shrn.guard = F::from_bool(g);
        core_row.shrn.sticky = F::from_bool(s);
        (g, s)
    } else {
        core_row.shift = F::ZERO;
        core_row.shrn = ShrnCols::<F, 4>::default();
        (false, false)
    };
    let y0 = core_row.shrn.y[0].as_canonical_u32();
    let inexact = guard || sticky;
    let rne_round = guard && (sticky || (y0 & 1) == 1);
    let round_up = match mode {
        RoundingMode::Rtz => false,
        RoundingMode::Rne => rne_round,
        RoundingMode::Rmm => guard,
        RoundingMode::Rdn => negate && inexact,
        RoundingMode::Rup => !negate && inexact,
    };
    core_row.inexact = F::from_bool(inexact);
    core_row.rne_round = F::from_bool(rne_round);
    core_row.round_up = F::from_bool(round_up);
    core_row.y0_high7 = F::from_u32(y0 >> 1);
    core_row.lsb = F::from_u32(y0 & 1);
    // Mirrors the AIR's `range_check(y0_high7, 7)`, which is gated by sel_wit.
    if sel_wit {
        range_checker.add_count(y0 >> 1, 7);
    }

    if sel_wit {
        let mag: u64 = if negate {
            // wit = -(y + round_up)
            let m: u64 = ((y0 as u64)
                | (core_row.shrn.y[1].as_canonical_u32() as u64) << 8
                | (core_row.shrn.y[2].as_canonical_u32() as u64) << 16
                | (core_row.shrn.y[3].as_canonical_u32() as u64) << 24)
                + round_up as u64;
            0u64.wrapping_sub(m)
        } else {
            let m: u64 = ((y0 as u64)
                | (core_row.shrn.y[1].as_canonical_u32() as u64) << 8
                | (core_row.shrn.y[2].as_canonical_u32() as u64) << 16
                | (core_row.shrn.y[3].as_canonical_u32() as u64) << 24)
                + round_up as u64;
            m
        };
        let mag_bytes: [u32; 4] = core::array::from_fn(|i| ((mag >> (i * 8)) & 0xFF) as u32);
        if negate {
            // Borrow chain: wit[i] = (255 - y[i]) + c_in - carry[i] * 256 with
            // c_in = 1 - round_up for byte 0, then carry[i-1].
            let y: [u32; 4] = core::array::from_fn(|i| core_row.shrn.y[i].as_canonical_u32());
            let mut carry_in = 1 - round_up as u32;
            for i in 0..4 {
                let lhs = (255 - y[i]) + carry_in;
                core_row.carry[i] = F::from_u32(lhs >> 8);
                carry_in = lhs >> 8;
                debug_assert_eq!(mag_bytes[i], core_row.wit[i].as_canonical_u32());
            }
        } else {
            // Carry chain: wit[i] + carry[i] * 256 = y[i] + c_in.
            let y: [u32; 4] = core::array::from_fn(|i| core_row.shrn.y[i].as_canonical_u32());
            let mut carry_in = round_up as u32;
            for i in 0..4 {
                let sum = y[i] + carry_in;
                core_row.carry[i] = F::from_u32(sum >> 8);
                carry_in = sum >> 8;
                debug_assert_eq!(mag_bytes[i], core_row.wit[i].as_canonical_u32());
            }
            debug_assert_eq!(carry_in, 0, "magnitude + round_up must fit in 32 bits");
        }
    } else {
        for i in 0..4 {
            core_row.carry[i] = F::ZERO;
        }
    }

    core_row.is_valid = F::ONE;
}

/// Build a `ShrnCols<4>` witness and register range-checker counts for ShrnGadget.
fn make_shrn_cols<F: PrimeField32>(
    x: [u32; 4],
    shift: usize,
    range_checker: &SharedVariableRangeCheckerChip,
) -> ShrnCols<F, 4> {
    let shift = shift.min(4 * SHLIMB_BITS - 1);
    let (y, q, r) = run_shrn(&x, shift);
    let (guard, sticky) = crate::fp_shift::run_shrn_round(&x, shift);
    let mut limb_shift_marker = [F::ZERO; 4];
    let mut bit_shift_marker = [F::ZERO; SHLIMB_BITS];
    limb_shift_marker[q] = F::ONE;
    bit_shift_marker[r] = F::ONE;

    let pc = x[q] & ((1u32 << r) - 1);
    let pmsb = if r >= 1 { (pc >> (r - 1)) & 1 } else { 0 };
    let prest = if r >= 1 {
        pc - pmsb * (1u32 << (r - 1))
    } else {
        0
    };
    let hf = if q >= 1 { x[q - 1] } else { 0 };
    let hmsb = if r == 0 { (hf >> 7) & 1 } else { 0 };
    let hrest = if r == 0 { hf - hmsb * 128 } else { 0 };
    let full_rge1: u32 = (0..q).map(|k| x[k]).sum();
    let full_r0: u32 = (0..q.saturating_sub(1)).map(|k| x[k]).sum();
    let lost_combined = if r >= 1 {
        prest + full_rge1
    } else {
        hrest + full_r0
    };
    let combined_inv = if lost_combined != 0 {
        F::from_u32(lost_combined).try_inverse().unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };

    for i in 0..4 {
        range_checker.add_count(x[i] & ((1u32 << r) - 1), r);
        range_checker.add_count(y[i], 8);
    }
    if r >= 1 {
        range_checker.add_count(prest, r - 1);
    } else {
        range_checker.add_count(hrest, 7);
    }

    ShrnCols {
        x: core::array::from_fn(|i| F::from_u32(x[i])),
        shift: F::from_u32(shift as u32),
        enable: F::ONE,
        limb_shift_marker,
        bit_shift_marker,
        bit_mult: F::from_u32(1u32 << r),
        bit_shift_carry: core::array::from_fn(|i| F::from_u32(x[i] & ((1u32 << r) - 1))),
        y: core::array::from_fn(|i| F::from_u32(y[i])),
        guard: F::from_u32(guard),
        sticky: F::from_bool(sticky),
        pmsb: F::from_u32(pmsb),
        prest: F::from_u32(prest),
        hmsb: F::from_u32(hmsb),
        hrest: F::from_u32(hrest),
        lost_combined: F::from_u32(lost_combined),
        combined_inv,
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::BorrowMut;
    use std::sync::Arc;

    use openvm_circuit::arch::{BasicAdapterInterface, MinimalInstruction, VmCoreAir};
    use openvm_circuit_primitives::is_less_than::IsLtSubAir;
    use openvm_circuit_primitives::var_range::{VariableRangeCheckerBus, VariableRangeCheckerChip};
    use openvm_circuit_primitives::StructReflectionHelper;
    use openvm_stark_sdk::p3_baby_bear::BabyBear;

    use super::*;
    use crate::test_utils::NumericBuilder;

    type F = BabyBear;
    type TestI = BasicAdapterInterface<F, MinimalInstruction<F>, 1, 1, 4, 4>;

    /// Inputs hitting every in-range class: ties, |x| < 1 (incl. exactly 1/2,
    /// subnormal, zero), negatives, the exp = 127 and exp = 158 boundaries.
    const IN_RANGE: [u32; 16] = [
        0x3FC00000, // 1.5
        0xC0200000, // -2.5
        0x40600000, // 3.5
        0xC0600000, // -3.5
        0xBF800001, // -1.0000001
        0x4A800001, // 2^22 + 0.5
        0xCAFFFFFF, // -(2^23 - 0.75)
        0x3F000000, // 0.5
        0xBF000000, // -0.5
        0xBF000001, // -(0.5 + ulp)
        0x3EFFFFFF, // 0.5 - ulp
        0xBF7FFFFF, // -(1 - ulp)
        0x80000001, // -min subnormal
        0x3F800000, // 1.0 (exp 127)
        0x4F7FFFFF, // 2^32 - 256 (.wu in range, exp 158)
        0xCEFFFFFF, // -(2^31 - 128) (.w in range)
    ];

    /// Inputs on the special paths, whose results must be mode independent.
    const SPECIAL: [u32; 8] = [
        0x7FC00000, // NaN -> max
        0x7FA00001, // sNaN
        0x7F800000, // +inf
        0xFF800000, // -inf
        0x4F000000, // 2^31 (.w saturates, .wu in range)
        0xCF000000, // -2^31 (.w -> i32::MIN via saturation)
        0xCF000001, // -(2^31 + 256) (.w saturates, .wu negative -> 0)
        0x4F800000, // 2^32 (saturates both)
    ];

    fn row(a_bits: u32, is_wu: bool, mode: RoundingMode) -> Vec<F> {
        let chip = Arc::new(VariableRangeCheckerChip::new(VariableRangeCheckerBus::new(
            0, 16,
        )));
        let lt_air = IsLtSubAir::new(chip.bus(), 8);
        let mut buf = vec![F::ZERO; FcvtF2ICoreCols::<F>::width()];
        let row: &mut FcvtF2ICoreCols<F> = buf.as_mut_slice().borrow_mut();
        fill_fcvt_f2i_witness(row, a_bits, is_wu, mode, &chip, &lt_air);
        buf
    }

    fn eval(buf: &[F]) -> NumericBuilder<F> {
        let air = FcvtF2ICoreAir::new(VariableRangeCheckerBus::new(0, 16), FpOpcode::CLASS_OFFSET);
        let mut b = NumericBuilder::new(vec![]);
        VmCoreAir::<NumericBuilder<F>, TestI>::eval(&air, &mut b, buf, F::ZERO);
        b
    }

    fn all_modes() -> impl Iterator<Item = (bool, RoundingMode)> {
        [false, true]
            .into_iter()
            .flat_map(|is_wu| RoundingMode::ALL.into_iter().map(move |mode| (is_wu, mode)))
    }

    #[test]
    fn honest_rows_pass() {
        for (bits, is_wu) in [
            (3.7f32.to_bits(), false),
            ((-3.7f32).to_bits(), false),
            (5e9f32.to_bits(), true), // saturates for .w, in-range for .wu
            ((-3.0f32).to_bits(), true), // negative -> 0 for .wu
            (0x00000001, false),      // subnormal -> 0
            (0x4F7FFFFF, true),       // ~2^32-128, .wu in-range
        ] {
            for is_wu in [is_wu, !is_wu] {
                let buf = row(bits, is_wu, RoundingMode::Rtz);
                assert!(
                    eval(&buf).ok(),
                    "fcvt_f2i a={bits:08x} wu={is_wu}: {:?}",
                    eval(&buf).failures
                );
            }
        }
    }

    #[test]
    fn honest_rows_pass_all_modes() {
        for bits in IN_RANGE.iter().chain(SPECIAL.iter()).copied() {
            for (is_wu, mode) in all_modes() {
                let buf = row(bits, is_wu, mode);
                let b = eval(&buf);
                assert!(
                    b.ok(),
                    "fcvt_f2i a={bits:08x} wu={is_wu} {mode:?}: {:?}",
                    b.failures
                );
            }
        }
    }

    /// Witness bytes must agree with the native reference for every mode.
    #[test]
    fn witness_matches_reference_all_modes() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let mut inputs: Vec<u32> = IN_RANGE.to_vec();
        inputs.extend(SPECIAL);
        // Small-magnitude values (exp in [120, 160]) plus fully random ones.
        for _ in 0..400 {
            let exp = 120 + next() % 45;
            inputs.push(((next() & 1) << 31) | (exp << 23) | (next() & 0x7F_FFFF));
        }
        for _ in 0..400 {
            inputs.push(next());
        }
        let chip = Arc::new(VariableRangeCheckerChip::new(VariableRangeCheckerBus::new(
            0, 16,
        )));
        let lt_air = IsLtSubAir::new(chip.bus(), 8);
        for bits in inputs {
            for (is_wu, mode) in all_modes() {
                let mut buf = vec![F::ZERO; FcvtF2ICoreCols::<F>::width()];
                let r: &mut FcvtF2ICoreCols<F> = buf.as_mut_slice().borrow_mut();
                fill_fcvt_f2i_witness(r, bits, is_wu, mode, &chip, &lt_air);
                let want = fcvt_f2i_result(bits, is_wu, mode);
                let got = u32::from_le_bytes(core::array::from_fn(|i| {
                    r.result[i].as_canonical_u32() as u8
                }));
                assert_eq!(got, want, "a={bits:08x} wu={is_wu} {mode:?}");
                assert!(eval(&buf).ok(), "a={bits:08x} wu={is_wu} {mode:?}");
            }
        }
    }

    #[test]
    fn zero_padding_row_passes() {
        let mut buf = vec![F::ZERO; FcvtF2ICoreCols::<F>::width()];
        let row: &mut FcvtF2ICoreCols<F> = buf.as_mut_slice().borrow_mut();
        row.is_valid = F::ZERO;
        assert!(eval(&buf).ok());
    }

    #[test]
    fn corrupt_result_byte_rejected() {
        let mut buf = row(3.7f32.to_bits(), false, RoundingMode::Rtz);
        let row: &mut FcvtF2ICoreCols<F> = buf.as_mut_slice().borrow_mut();
        row.result[0] += F::ONE;
        assert!(!eval(&buf).ok(), "corrupting a result byte must fail");
    }

    /// A mode flag flipped on its own breaks the one-hot / opcode pin.
    #[test]
    fn corrupt_mode_flag_rejected() {
        for (is_wu, mode) in all_modes() {
            let buf = row(2.5f32.to_bits(), is_wu, mode);
            let flags = ["rtz_flag", "rne_flag", "rdn_flag", "rup_flag", "rmm_flag"];
            for flag in flags {
                let mut bad = buf.clone();
                let r: &mut FcvtF2ICoreCols<F> = bad.as_mut_slice().borrow_mut();
                match flag {
                    "rtz_flag" => r.rtz_flag = F::ONE - r.rtz_flag,
                    "rne_flag" => r.rne_flag = F::ONE - r.rne_flag,
                    "rdn_flag" => r.rdn_flag = F::ONE - r.rdn_flag,
                    "rup_flag" => r.rup_flag = F::ONE - r.rup_flag,
                    _ => r.rmm_flag = F::ONE - r.rmm_flag,
                }
                let b = eval(&bad);
                assert!(!b.ok(), "{mode:?} wu={is_wu}: flipping {flag} must fail");
            }
        }
    }

    /// `round_up` is pinned on every `sel_wit` row: flipping it (±1) must
    /// fail, for both the carry and the borrow path.
    #[test]
    fn corrupt_round_up_rejected() {
        for bits in [
            2.5f32.to_bits(),
            0xC0200000,
            0x3F000000,
            0xBF000000,
            0x3F800001,
        ] {
            for (is_wu, mode) in all_modes() {
                let buf = row(bits, is_wu, mode);
                let r: &FcvtF2ICoreCols<F> = buf.as_slice().borrow();
                if r.sel_wit != F::ONE {
                    continue;
                }
                for delta in [F::ONE, F::NEG_ONE] {
                    let mut bad = buf.clone();
                    let br: &mut FcvtF2ICoreCols<F> = bad.as_mut_slice().borrow_mut();
                    br.round_up += delta;
                    let b = eval(&bad);
                    assert!(
                        !b.ok(),
                        "a={bits:08x} wu={is_wu} {mode:?}: round_up += {delta:?} must fail"
                    );
                }
            }
        }
    }

    /// `guard` / `sticky` on the |x| < 1 rows must be pinned by the
    /// classification constraints (the shift gadget is disabled there).
    #[test]
    fn corrupt_small_fraction_bits_rejected() {
        for bits in [
            0x3F000000u32,
            0xBF000001,
            0x3EFFFFFF,
            0x80000001,
            0x00000000,
        ] {
            for (is_wu, mode) in all_modes() {
                let buf = row(bits, is_wu, mode);
                let r: &FcvtF2ICoreCols<F> = buf.as_slice().borrow();
                if r.sel_wit != F::ONE {
                    continue;
                }
                for col in ["guard", "sticky"] {
                    let mut bad = buf.clone();
                    let br: &mut FcvtF2ICoreCols<F> = bad.as_mut_slice().borrow_mut();
                    if col == "guard" {
                        br.shrn.guard = F::ONE - br.shrn.guard;
                    } else {
                        br.shrn.sticky = F::ONE - br.shrn.sticky;
                    }
                    let b = eval(&bad);
                    assert!(
                        !b.ok(),
                        "a={bits:08x} wu={is_wu} {mode:?}: flipping {col} must fail"
                    );
                }
            }
        }
    }

    /// Result bytes must be pinned across input classes and modes.
    #[test]
    fn corruption_sweep_pins_result() {
        use crate::test_utils::assert_columns_constrained;
        let names = FcvtF2ICoreCols::<F>::struct_reflection().unwrap_or_default();
        let eval_full = |b: &mut NumericBuilder<F>, cols: &[F]| {
            VmCoreAir::<NumericBuilder<F>, TestI>::eval(
                &FcvtF2ICoreAir::new(VariableRangeCheckerBus::new(0, 16), FpOpcode::CLASS_OFFSET),
                b,
                cols,
                F::ZERO,
            );
        };
        let pinned = [
            "result__0",
            "result__1",
            "result__2",
            "result__3",
            "sel_wit",
            "s_small",
            "rtz_flag",
            "rne_flag",
            "rdn_flag",
            "rup_flag",
            "rmm_flag",
            "eq_126",
            "a_exp_is_zero",
        ];
        for (bits, is_wu) in [
            (3.7f32.to_bits(), false),
            ((-3.7f32).to_bits(), false),
            (5e9f32.to_bits(), true),
            (0x7FC00000, false),
            (0x00000001, false),
        ] {
            for (_, mode) in all_modes().filter(|&(wu, _)| wu == is_wu) {
                let buf = row(bits, is_wu, mode);
                assert!(eval(&buf).ok(), "honest fcvt_f2i failed");
                assert_columns_constrained(
                    &buf,
                    eval_full,
                    &names,
                    &pinned,
                    &format!("fcvt_f2i a={bits:08x} wu={is_wu} {mode:?}"),
                );
            }
        }
    }

    /// On in-range rows the rounding machinery itself must be pinned.
    #[test]
    fn corruption_sweep_pins_rounding() {
        use crate::test_utils::assert_columns_constrained;
        let names = FcvtF2ICoreCols::<F>::struct_reflection().unwrap_or_default();
        let eval_full = |b: &mut NumericBuilder<F>, cols: &[F]| {
            VmCoreAir::<NumericBuilder<F>, TestI>::eval(
                &FcvtF2ICoreAir::new(VariableRangeCheckerBus::new(0, 16), FpOpcode::CLASS_OFFSET),
                b,
                cols,
                F::ZERO,
            );
        };
        let pinned = [
            "round_up",
            "inexact",
            "rne_round",
            "lsb",
            "y0_high7",
            "negate",
            "shrn__guard",
            "shrn__sticky",
        ];
        for bits in IN_RANGE {
            for (is_wu, mode) in all_modes() {
                let buf = row(bits, is_wu, mode);
                let r: &FcvtF2ICoreCols<F> = buf.as_slice().borrow();
                if r.sel_wit != F::ONE {
                    continue;
                }
                assert_columns_constrained(
                    &buf,
                    eval_full,
                    &names,
                    &pinned,
                    &format!("fcvt_f2i a={bits:08x} wu={is_wu} {mode:?}"),
                );
            }
        }
    }
}
