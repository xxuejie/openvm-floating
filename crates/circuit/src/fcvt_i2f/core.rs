use std::borrow::{Borrow, BorrowMut};

use openvm_circuit::{
    arch::*,
    system::memory::{online::TracingMemory, MemoryAuxColsFactory},
};
use openvm_circuit_primitives::{
    var_range::{SharedVariableRangeCheckerChip, VariableRangeCheckerBus},
    AlignedBytesBorrow, ColumnsAir, StructReflection, StructReflectionHelper,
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

use crate::fp_shift::{run_shrn, run_shrn_round, ShrnCols, ShrnGadget, SHLIMB_BITS};

/// IEEE 754 / RISC-V FCVT.S.W: convert i32 to f32 under `mode` (C casts use RNE).
pub fn fcvt_s_w(x: u32, mode: RoundingMode) -> u32 {
    fcvt_i2f_result(x, false, mode)
}

/// IEEE 754 / RISC-V FCVT.S.WU: convert u32 to f32 under `mode`.
pub fn fcvt_s_wu(x: u32, mode: RoundingMode) -> u32 {
    fcvt_i2f_result(x, true, mode)
}

/// Reference semantics of `fcvt.s.w` (`is_wu = false`) / `fcvt.s.wu`
/// (`is_wu = true`) under the static rounding mode `mode`.
///
/// Every i32/u32 is exactly representable in `f64`, so the exact value and
/// its two bracketing f32 neighbours can be compared exactly. The RNE result
/// (Rust's `as f32`) is one of the two neighbours; a directed mode picks the
/// neighbour on its side, and RMM differs from RNE only at an exact tie.
pub fn fcvt_i2f_result(x: u32, is_wu: bool, mode: RoundingMode) -> u32 {
    let v: f64 = if is_wu { x as f64 } else { (x as i32) as f64 };
    let rne = (v as f32).to_bits();
    if mode == RoundingMode::Rne || f32::from_bits(rne) as f64 == v {
        return rne; // exact, or already the nearest-even value
    }
    let r = f32::from_bits(rne);
    // v lies strictly between two adjacent f32 values lo < v < hi.
    let (lo, hi) = if (r as f64) < v {
        (r, r.next_up())
    } else {
        (r.next_down(), r)
    };
    let bits = match mode {
        RoundingMode::Rtz => {
            if v > 0.0 {
                lo
            } else {
                hi
            }
        }
        RoundingMode::Rdn => lo,
        RoundingMode::Rup => hi,
        RoundingMode::Rmm => {
            let mid = (lo as f64 + hi as f64) / 2.0;
            if v == mid {
                // tie: away from zero
                if v > 0.0 {
                    hi
                } else {
                    lo
                }
            } else {
                r
            }
        }
        RoundingMode::Rne => unreachable!("handled above"),
    };
    bits.to_bits()
}

#[repr(C)]
#[derive(AlignedBorrow, StructReflection, Debug)]
pub struct FcvtI2FCoreCols<T> {
    pub a: [T; 4], // integer input bytes

    // === Input decomposition ===
    pub a_sign: T, // bit 31 (signed interpretation)
    pub a_hi: T,   // low 7 bits of byte 3
    pub a_sum_inv: T,
    pub a_is_zero: T,

    // === Result float decomposition ===
    pub r_sign: T,
    pub r_exp_lo: T,
    pub r_mant2: T,
    pub r_hi: T,
    pub r_exp_zero_inv: T,
    pub r_exp_max_inv: T,
    pub r_mant_sum_inv: T,
    pub r_exp_is_zero: T,
    pub r_mant_is_zero: T,
    pub r_is_zero: T,

    pub ws_flag: T,
    pub wu_flag: T,

    // === Rounding mode (one-hot when valid; rne_flag is the plain FCVT_S_W[U]) ===
    pub rne_flag: T,
    pub rtz_flag: T,
    pub rdn_flag: T,
    pub rup_flag: T,
    pub rmm_flag: T,

    // === Conversion (magnitude normalize + round) ===
    pub mag: [T; 4],          // |integer| bytes (.w neg ⇒ two's complement of a)
    pub neg_carry: [T; 4],    // two's-complement borrow chain for the magnitude
    pub s_convert: T,         // !a_is_zero (the normalize/round path runs)
    pub shift: T,             // result_exp - 126 (right-shift amount of x = mag<<24)
    pub shrn: ShrnCols<T, 7>, // sig = (mag << 24) >> shift, with guard/sticky
    pub y0_high7: T,          // shrn.y[0] >> 1
    pub lsb: T,               // bit 0 of shrn.y[0] (mantissa LSB for RNE tie)
    pub inexact: T,           // discarded bits != 0 (guard || sticky)
    pub rne_round: T,         // RNE decision on the discarded bits: guard && (sticky || lsb)
    pub round_up: T,          // round the magnitude away from zero by one ULP
    pub rc0: T,               // rounding carry out of mantissa byte 0
    pub rc1: T,               // rounding carry out of mantissa byte 1
    pub rc2: T,               // rounding carry into the implicit bit (exponent)
    pub rc2_rem: T,           // rounded top 7 mantissa bits
    pub y2_lo7: T,            // shrn.y[2] - 128 (implicit-bit anchor, 7 bits)

    pub result: [T; 4],
    pub is_valid: T,
}

#[derive(Copy, Clone, Debug, derive_new::new, ColumnsAir)]
#[columns_via(FcvtI2FCoreCols<u8>)]
pub struct FcvtI2FCoreAir {
    pub range_bus: VariableRangeCheckerBus,
    pub offset: usize,
}

impl<F: Field> BaseAir<F> for FcvtI2FCoreAir {
    fn width(&self) -> usize {
        FcvtI2FCoreCols::<F>::width()
    }
}
impl<F: Field> BaseAirWithPublicValues<F> for FcvtI2FCoreAir {}

impl<AB, I> VmCoreAir<AB, I> for FcvtI2FCoreAir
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
        let cols: &FcvtI2FCoreCols<AB::Var> = local_core.borrow();

        let f2: AB::F = AB::F::from_u32(2);
        let f128: AB::F = AB::F::from_u32(128);
        let f255: AB::F = AB::F::from_u32(255);
        let one = AB::Expr::ONE;

        // ── Booleanity ───────────────────────────────────────────────────
        builder.assert_bool(cols.is_valid);
        builder.assert_bool(cols.a_sign);
        builder.assert_bool(cols.a_is_zero);
        builder.assert_bool(cols.r_sign);
        builder.assert_bool(cols.r_exp_lo);
        builder.assert_bool(cols.r_exp_is_zero);
        builder.assert_bool(cols.r_mant_is_zero);
        builder.assert_bool(cols.r_is_zero);
        builder.assert_bool(cols.ws_flag);
        builder.assert_bool(cols.wu_flag);
        for m in [
            cols.rne_flag,
            cols.rtz_flag,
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
            cols.rne_flag + cols.rtz_flag + cols.rdn_flag + cols.rup_flag + cols.rmm_flag,
        );

        // ── Input decomposition ──────────────────────────────────────────
        builder.assert_eq(cols.a[3], cols.a_hi + cols.a_sign * f128);
        // Pin the decomposition: a_hi must be range-checked to 7 bits, or
        // a_sign is a free field choice (result sign / negation path).
        self.range_bus
            .range_check(cols.a_hi.into(), 7)
            .eval(builder, cols.is_valid.into());
        let a_sum = cols.a[0] + cols.a[1] + cols.a[2] + cols.a[3];
        builder
            .when(cols.is_valid)
            .assert_eq(cols.a_is_zero, one.clone() - a_sum.clone() * cols.a_sum_inv);
        builder.assert_zero(a_sum * cols.a_is_zero);

        // ── Result decomposition ─────────────────────────────────────────
        builder.assert_eq(cols.result[2], cols.r_mant2 + cols.r_exp_lo * f128);
        builder.assert_eq(cols.result[3], cols.r_hi + cols.r_sign * f128);
        let r_exp = cols.r_exp_lo + cols.r_hi * f2;
        let r_mant_sum = cols.result[0] + cols.result[1] + cols.r_mant2;

        // The result of int -> float conversion is never NaN or infinite:
        // prove r_exp != 255 via an inverse.
        builder
            .when(cols.is_valid)
            .assert_one((AB::Expr::from(f255) - r_exp.clone()) * cols.r_exp_max_inv);

        // Zero input iff zero result (+0.0)
        builder.when(cols.is_valid).assert_eq(
            cols.r_exp_is_zero,
            one.clone() - r_exp.clone() * cols.r_exp_zero_inv,
        );
        builder.assert_zero(r_exp * cols.r_exp_is_zero);
        builder.when(cols.is_valid).assert_eq(
            cols.r_mant_is_zero,
            one.clone() - r_mant_sum.clone() * cols.r_mant_sum_inv,
        );
        builder.assert_zero(r_mant_sum * cols.r_mant_is_zero);
        builder.assert_eq(cols.r_is_zero, cols.r_exp_is_zero * cols.r_mant_is_zero);
        builder.assert_eq(cols.r_is_zero, cols.a_is_zero);

        // Result sign: 0 for .wu and for zero input; a_sign for .w otherwise.
        builder.assert_eq(
            cols.r_sign,
            (one.clone() - cols.wu_flag) * cols.a_sign * (one.clone() - cols.a_is_zero),
        );

        // ── Conversion: magnitude normalize + RNE round ─────────────────
        self.eval_convert(builder, cols);

        // Range check input and result bytes.
        for i in 0..4 {
            self.range_bus
                .range_check(cols.a[i].into(), 8)
                .eval(builder, cols.is_valid.into());
            self.range_bus
                .range_check(cols.result[i].into(), 8)
                .eval(builder, cols.is_valid.into());
        }

        // opcode = FCVT_S_W + wu + 2 * (mode index), mode order RNE, RTZ, RDN, RUP, RMM.
        let i2f = cols.ws_flag + cols.wu_flag;
        let mode_idx = cols.rtz_flag
            + AB::Expr::from(f2) * cols.rdn_flag
            + AB::Expr::from_usize(3) * cols.rup_flag
            + AB::Expr::from_usize(4) * cols.rmm_flag;
        let expected_opcode = cols.ws_flag * AB::F::from_u32(FpOpcode::FCVT_S_W as u32)
            + cols.wu_flag * AB::F::from_u32(FpOpcode::FCVT_S_WU as u32)
            + i2f * AB::Expr::from(f2) * mode_idx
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

impl FcvtI2FCoreAir {
    /// Constrain the int→float conversion (RNE) for nonzero inputs.
    ///
    /// The magnitude `m = |integer|` is placed at `x = m << 24` (7 bytes); the
    /// result significand is `sig = x >> (r_exp - 126)`, which lands the leading
    /// bit at position 23 (the implicit bit) — the shift is forced because the
    /// high output bytes must be zero and bit 23 must be set. RNE rounding uses
    /// the ShrnGadget's guard/sticky plus the mantissa LSB. Zero input ⇒ +0
    /// (handled elsewhere).
    fn eval_convert<AB: InteractionBuilder>(
        &self,
        builder: &mut AB,
        cols: &FcvtI2FCoreCols<AB::Var>,
    ) {
        let f2: AB::F = AB::F::from_u32(2);
        let f126: AB::F = AB::F::from_u32(126);
        let f127: AB::F = AB::F::from_u32(127);
        let f128: AB::F = AB::F::from_u32(128);
        let f24: AB::F = AB::F::from_u32(24);
        let f255: AB::F = AB::F::from_u32(255);
        let f256: AB::F = AB::F::from_u32(1 << SHLIMB_BITS);
        let one = AB::Expr::ONE;

        let r_exp = cols.r_exp_lo + cols.r_hi * f2;

        // s_convert = !a_is_zero (the normalize/round path runs on nonzero input).
        builder
            .when(cols.is_valid)
            .assert_eq(cols.s_convert, one.clone() - cols.a_is_zero);
        builder.assert_bool(cols.s_convert);
        let s = cols.s_convert;

        // ── Magnitude: m = a, except .w negative ⇒ m = -a (two's complement) ──
        let negate_input = cols.ws_flag * cols.a_sign;
        for i in 0..4 {
            builder.assert_bool(cols.neg_carry[i]);
        }
        // byte 0: mag[0] = a[0]            when !negate
        //         mag[0] = (255-a[0])+1 - neg_carry[0]*256  when negate
        builder
            .when(s * (one.clone() - negate_input.clone()))
            .assert_eq(cols.mag[0], cols.a[0]);
        builder.when(s * negate_input.clone()).assert_eq(
            cols.mag[0],
            (AB::Expr::from(f255) - cols.a[0]) + AB::Expr::ONE - cols.neg_carry[0] * f256,
        );
        for i in 1..4 {
            builder
                .when(s * (one.clone() - negate_input.clone()))
                .assert_eq(cols.mag[i], cols.a[i]);
            builder.when(s * negate_input.clone()).assert_eq(
                cols.mag[i],
                (AB::Expr::from(f255) - cols.a[i]) + cols.neg_carry[i - 1]
                    - cols.neg_carry[i] * f256,
            );
        }

        // x = mag << 24 = [0, 0, 0, mag[0], mag[1], mag[2], mag[3]] (7 bytes).
        builder.when(s).assert_zero(cols.shrn.x[0]);
        builder.when(s).assert_zero(cols.shrn.x[1]);
        builder.when(s).assert_zero(cols.shrn.x[2]);
        builder.when(s).assert_eq(cols.shrn.x[3], cols.mag[0]);
        builder.when(s).assert_eq(cols.shrn.x[4], cols.mag[1]);
        builder.when(s).assert_eq(cols.shrn.x[5], cols.mag[2]);
        builder.when(s).assert_eq(cols.shrn.x[6], cols.mag[3]);

        // Right shift by (r_exp - 126 - rc2) = un-rounded exponent - 126: the shift
        // that lands the leading bit at position 23. (r_exp = shift + 126 + rc2 is
        // constrained below; rc2 is the rounding carry into the implicit bit.)
        let shrn = ShrnGadget::new(self.range_bus);
        shrn.eval_shrn(builder, &cols.shrn);
        builder.when(s).assert_eq(cols.shrn.shift, cols.shift);
        builder.assert_eq(cols.shrn.enable, s);

        // Bits above the 24-bit significand must be zero (forces shift large enough).
        for i in 3..7 {
            builder.when(s).assert_zero(cols.shrn.y[i]);
        }
        // Implicit bit at position 23 (forces shift small enough): shrn.y[2] >= 128,
        // i.e. (shrn.y[2] - 128) is a 7-bit value used in the carry chain below.

        // ── Rounding decision ───────────────────────────────────────────
        // lsb = bit 0 of shrn.y[0] (mantissa LSB); guard/sticky from the gadget
        // describe the discarded bits, i.e. the excess of |value| over the
        // truncated significand (times 2^(shift - 8)).
        builder
            .when(s)
            .assert_eq(cols.shrn.y[0], cols.y0_high7 * f2 + cols.lsb);
        builder.assert_bool(cols.lsb);
        self.range_bus
            .range_check(cols.y0_high7.into(), 7)
            .eval(builder, s);
        builder.assert_bool(cols.shrn.guard);
        builder.assert_bool(cols.shrn.sticky);
        // The decision is split over intermediate booleans to keep every
        // constraint within the STARK max degree of 4:
        //   inexact   = guard || sticky                   (deg 3 under `s`)
        //   rne_round = guard && (sticky || lsb)         (deg 4 under `s`)
        //   round_up  = rne * rne_round + rmm * guard
        //               + (rdn * r_sign + rup * (1 - r_sign)) * inexact (deg 4 under `s`)
        // RDN / RUP act on the *value*: for a negative result (r_sign) the
        // magnitude rounds the other way.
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
        let round_up = cols.rne_flag * cols.rne_round
            + cols.rmm_flag * cols.shrn.guard
            + cols.rdn_flag * cols.r_sign * cols.inexact
            + cols.rup_flag * (one.clone() - cols.r_sign) * cols.inexact;
        builder.when(s).assert_eq(cols.round_up, round_up);
        builder.assert_bool(cols.round_up);

        // ── Output reconstruction ───────────────────────────────────────
        // result mantissa = shrn.y[0..2] ++ (shrn.y[2]&0x7F), rounded up by round_up.
        builder.assert_bool(cols.rc0);
        builder.assert_bool(cols.rc1);
        builder.assert_bool(cols.rc2);
        builder.when(s).assert_eq(
            cols.result[0] + cols.rc0 * f256,
            cols.shrn.y[0] + cols.round_up,
        );
        builder
            .when(s)
            .assert_eq(cols.result[1] + cols.rc1 * f256, cols.shrn.y[1] + cols.rc0);
        // top7c = (shrn.y[2] - 128) + rc1 = rc2_rem + rc2*128.
        // The implicit bit must be present: enforce y[2] >= 128 directly
        // (otherwise shift = honest+1 slips through when rc1 = 1).
        builder
            .when(s)
            .assert_eq(cols.shrn.y[2], cols.y2_lo7 + f128);
        self.range_bus
            .range_check(cols.y2_lo7.into(), 7)
            .eval(builder, s);
        builder
            .when(s)
            .assert_eq(cols.y2_lo7 + cols.rc1, cols.rc2_rem + cols.rc2 * f128);
        self.range_bus
            .range_check(cols.rc2_rem.into(), 7)
            .eval(builder, s);
        builder
            .when(s)
            .assert_eq(cols.result[2], cols.rc2_rem + cols.r_exp_lo * f128);
        builder
            .when(s)
            .assert_eq(cols.result[3], cols.r_hi + cols.r_sign * f128);
        // r_exp = shift + 126 + rc2 (exponent gains the rounding carry into the
        // implicit bit). The result is never inf (r_exp != 255 is constrained
        // elsewhere); rc2 ∈ {0,1} and r_exp <= 159 < 255 here.
        builder
            .when(s)
            .assert_eq(r_exp.clone(), cols.shift + f126 + cols.rc2);
        // range-check the magnitude bytes (bounds the integer input).
        for i in 0..4 {
            self.range_bus
                .range_check(cols.mag[i].into(), 8)
                .eval(builder, s);
        }
        let _ = (f127, f24);
    }
}

// === Record ===

#[repr(C)]
#[derive(AlignedBytesBorrow, Debug, Clone)]
pub struct FcvtI2FCoreRecord {
    pub a: [u8; 4],
    pub opcode: u8,
}

// === Executor ===

#[derive(Clone, Copy, derive_new::new)]
pub struct FcvtI2FExecutor<A> {
    adapter: A,
    pub offset: usize,
    pub read_as: u32,
    pub write_as: u32,
}

/// `(is_wu, mode)` of an `fcvt.s.w[u]` opcode.
pub(crate) fn opcode_info(opcode: FpOpcode) -> Option<(bool, RoundingMode)> {
    opcode.as_fcvt_i2f()
}

impl<A, F, RA> PreflightExecutor<F, RA> for FcvtI2FExecutor<A>
where
    F: PrimeField32,
    A: 'static
        + AdapterTraceExecutor<F, ReadData: Into<[[u8; 4]; 1]>, WriteData: From<[[u8; 4]; 1]>>,
    for<'buf> RA: RecordArena<
        'buf,
        EmptyAdapterCoreLayout<F, A>,
        (A::RecordMut<'buf>, &'buf mut FcvtI2FCoreRecord),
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
                msg: "fcvt_i2f: opcode is not an fcvt.s.w[u] opcode",
            })?;
        let result = fcvt_i2f_result(u32::from_le_bytes(a), is_wu, mode);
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

pub struct FcvtI2FFiller<A> {
    adapter: A,
    pub offset: usize,
    pub range_checker: SharedVariableRangeCheckerChip,
}

impl<A> FcvtI2FFiller<A> {
    pub fn new(adapter: A, range_checker: SharedVariableRangeCheckerChip, offset: usize) -> Self {
        Self {
            adapter,
            offset,
            range_checker,
        }
    }
}

impl<A, F> TraceFiller<F> for FcvtI2FFiller<A>
where
    F: PrimeField32,
    A: 'static + AdapterTraceFiller<F>,
{
    fn fill_trace_row(&self, mem_helper: &MemoryAuxColsFactory<F>, row_slice: &mut [F]) {
        let (adapter_row, mut core_row) = unsafe { row_slice.split_at_mut_unchecked(A::WIDTH) };
        self.adapter.fill_trace_row(mem_helper, adapter_row);
        let record: FcvtI2FCoreRecord = {
            // The shared reference must not outlive this block: the row bytes
            // are handed out as `&mut` columns below (Stacked/Tree Borrows).
            let record: &FcvtI2FCoreRecord = unsafe { get_record_from_slice(&mut core_row, ()) };
            record.clone()
        };
        let core_row: &mut FcvtI2FCoreCols<F> = core_row.borrow_mut();
        let a_bits = u32::from_le_bytes(record.a);
        let (is_wu, mode) = opcode_info(FpOpcode::from_usize(record.opcode as usize)).unwrap();
        fill_fcvt_i2f_witness(core_row, a_bits, is_wu, mode, &self.range_checker);
    }
}

/// Builds a full honest witness row for fcvt.s.w / fcvt.s.wu, mirroring the
/// production filler's core-filling logic.
fn fill_fcvt_i2f_witness<F: PrimeField32>(
    core_row: &mut FcvtI2FCoreCols<F>,
    a_bits: u32,
    is_wu: bool,
    mode: RoundingMode,
    range_checker: &SharedVariableRangeCheckerChip,
) {
    let result = fcvt_i2f_result(a_bits, is_wu, mode);

    let r_sign = (result >> 31) & 1;
    let r_exp = (result >> 23) & 0xFF;
    let r_mant = result & 0x7FFFFF;

    for i in 0..4 {
        core_row.a[i] = F::from_u32((a_bits >> (i * 8)) & 0xFF);
        core_row.result[i] = F::from_u32((result >> (i * 8)) & 0xFF);
        range_checker.add_count((a_bits >> (i * 8)) & 0xFF, 8);
        range_checker.add_count((result >> (i * 8)) & 0xFF, 8);
    }
    core_row.a_sign = F::from_u32((a_bits >> 31) & 1);
    core_row.a_hi = F::from_u32(((a_bits >> 24) & 0xFF) & 0x7F);
    range_checker.add_count(((a_bits >> 24) & 0xFF) & 0x7F, 7);
    let a_sum: u32 = (a_bits & 0xFF)
        + ((a_bits >> 8) & 0xFF)
        + ((a_bits >> 16) & 0xFF)
        + ((a_bits >> 24) & 0xFF);
    core_row.a_is_zero = F::from_bool(a_bits == 0);
    core_row.a_sum_inv = if a_bits != 0 {
        F::from_u32(a_sum).try_inverse().unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };

    core_row.r_sign = F::from_u32(r_sign);
    core_row.r_exp_lo = F::from_u32(r_exp & 1);
    core_row.r_mant2 = F::from_u32((r_mant >> 16) & 0x7F);
    core_row.r_hi = F::from_u32(r_exp >> 1);

    let r_exp_f = F::from_u32(r_exp);
    core_row.r_exp_is_zero = F::from_bool(r_exp == 0);
    core_row.r_exp_zero_inv = if r_exp != 0 {
        r_exp_f.try_inverse().unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };
    // result is never NaN/inf: r_exp != 255 always holds
    core_row.r_exp_max_inv = (F::from_u32(255) - r_exp_f)
        .try_inverse()
        .unwrap_or(F::ZERO);
    let r_mant_sum = (r_mant & 0xFF) + ((r_mant >> 8) & 0xFF) + ((r_mant >> 16) & 0x7F);
    core_row.r_mant_is_zero = F::from_bool(r_mant == 0);
    core_row.r_mant_sum_inv = if r_mant != 0 {
        F::from_u32(r_mant_sum).try_inverse().unwrap_or(F::ZERO)
    } else {
        F::ZERO
    };
    core_row.r_is_zero = F::from_bool(r_exp == 0 && r_mant == 0);

    core_row.ws_flag = F::from_bool(!is_wu);
    core_row.wu_flag = F::from_bool(is_wu);
    core_row.rne_flag = F::from_bool(mode == RoundingMode::Rne);
    core_row.rtz_flag = F::from_bool(mode == RoundingMode::Rtz);
    core_row.rdn_flag = F::from_bool(mode == RoundingMode::Rdn);
    core_row.rup_flag = F::from_bool(mode == RoundingMode::Rup);
    core_row.rmm_flag = F::from_bool(mode == RoundingMode::Rmm);

    // ── Conversion witness ───────────────────────────────────────────
    let s_convert = a_bits != 0;
    core_row.s_convert = F::from_bool(s_convert);
    let a_sign = (a_bits >> 31) & 1;
    let negate_input = !is_wu && a_sign == 1;
    // magnitude m = |integer|
    let m: u32 = if negate_input {
        (!a_bits).wrapping_add(1)
    } else {
        a_bits
    };
    for i in 0..4 {
        core_row.mag[i] = F::from_u32((m >> (i * 8)) & 0xFF);
    }
    // Recover the negation borrow chain (only meaningful when negate_input).
    if negate_input {
        let mut carry_in = 1u32;
        for i in 0..4 {
            let lhs = (255 - ((a_bits >> (i * 8)) & 0xFF)) + carry_in;
            core_row.neg_carry[i] = F::from_u32(lhs >> 8);
            carry_in = lhs >> 8;
        }
    } else {
        for i in 0..4 {
            core_row.neg_carry[i] = F::ZERO;
        }
    }

    if s_convert {
        // x = m << 24 (7 bytes), sig = x >> shift, shift = r_exp - 126.
        for i in 0..4 {
            range_checker.add_count((m >> (i * 8)) & 0xFF, 8);
        }
        let x: [u32; 7] = [
            0,
            0,
            0,
            m & 0xFF,
            (m >> 8) & 0xFF,
            (m >> 16) & 0xFF,
            (m >> 24) & 0xFF,
        ];
        let p = 31 - m.leading_zeros(); // top bit position
        let e_unrounded = p + 127;
        core_row.shift = F::from_u32(e_unrounded - 126);
        core_row.shrn = make_shrn_cols7::<F>(x, (e_unrounded - 126) as usize, range_checker);
        let y0 = core_row.shrn.y[0].as_canonical_u32();
        core_row.y0_high7 = F::from_u32(y0 >> 1);
        core_row.lsb = F::from_u32(y0 & 1);
        range_checker.add_count(y0 >> 1, 7);
        let guard = core_row.shrn.guard.as_canonical_u32() == 1;
        let sticky = core_row.shrn.sticky.as_canonical_u32() != 0;
        let inexact = guard || sticky;
        let rne_round = guard && (sticky || (y0 & 1) == 1);
        let round_up = match mode {
            RoundingMode::Rne => rne_round,
            RoundingMode::Rtz => false,
            RoundingMode::Rmm => guard,
            // The magnitude rounds up when the (negative) value rounds down.
            RoundingMode::Rdn => negate_input && inexact,
            RoundingMode::Rup => !negate_input && inexact,
        };
        core_row.inexact = F::from_bool(inexact);
        core_row.rne_round = F::from_bool(rne_round);
        core_row.round_up = F::from_bool(round_up);
        // Reconstruct carries from the native result vs the un-rounded sig.
        let y0v = core_row.shrn.y[0].as_canonical_u32();
        let y1v = core_row.shrn.y[1].as_canonical_u32();
        let y2v = core_row.shrn.y[2].as_canonical_u32();
        let sum0 = y0v + round_up as u32;
        let rc0 = sum0 >> 8;
        let sum1 = y1v + rc0;
        let rc1 = sum1 >> 8;
        let top7c = (y2v - 128) + rc1;
        let rc2 = top7c >> 7;
        let rc2_rem = top7c & 0x7F;
        core_row.rc0 = F::from_u32(rc0);
        core_row.rc1 = F::from_u32(rc1);
        core_row.rc2 = F::from_u32(rc2);
        core_row.rc2_rem = F::from_u32(rc2_rem);
        core_row.y2_lo7 = F::from_u32(y2v - 128);
        range_checker.add_count(rc2_rem, 7);
        range_checker.add_count(y2v - 128, 7);
        // Sanity: the reconstructed exponent must match the native result.
        debug_assert_eq!(
            (e_unrounded - 126) + 126 + rc2,
            r_exp,
            "fcvt_i2f exp mismatch: a={:08x}",
            a_bits
        );
        debug_assert_eq!((y2v - 128) + rc1, rc2_rem + rc2 * 128);
    } else {
        core_row.shift = F::ZERO;
        core_row.shrn = ShrnCols::<F, 7>::default();
        core_row.y0_high7 = F::ZERO;
        core_row.lsb = F::ZERO;
        core_row.inexact = F::ZERO;
        core_row.rne_round = F::ZERO;
        core_row.round_up = F::ZERO;
        core_row.rc0 = F::ZERO;
        core_row.rc1 = F::ZERO;
        core_row.rc2 = F::ZERO;
        core_row.rc2_rem = F::ZERO;
        core_row.y2_lo7 = F::ZERO;
    }

    core_row.is_valid = F::ONE;
}

/// Build a `ShrnCols<7>` witness and register range-checker counts for ShrnGadget.
fn make_shrn_cols7<F: PrimeField32>(
    x: [u32; 7],
    shift: usize,
    range_checker: &SharedVariableRangeCheckerChip,
) -> ShrnCols<F, 7> {
    const N: usize = 7;
    let shift = shift.min(N * SHLIMB_BITS - 1);
    let (y, q, r) = run_shrn(&x, shift);
    let (guard, sticky) = run_shrn_round(&x, shift);
    let mut limb_shift_marker = [F::ZERO; N];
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

    for i in 0..N {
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
    use openvm_circuit_primitives::var_range::{VariableRangeCheckerBus, VariableRangeCheckerChip};
    use openvm_circuit_primitives::StructReflectionHelper;
    use openvm_stark_sdk::p3_baby_bear::BabyBear;

    use super::*;
    use crate::test_utils::NumericBuilder;

    type F = BabyBear;
    type TestI = BasicAdapterInterface<F, MinimalInstruction<F>, 1, 1, 4, 4>;

    fn row(a_bits: u32, is_wu: bool, mode: RoundingMode) -> Vec<F> {
        let chip = Arc::new(VariableRangeCheckerChip::new(VariableRangeCheckerBus::new(
            0, 16,
        )));
        let mut buf = vec![F::ZERO; FcvtI2FCoreCols::<F>::width()];
        let row: &mut FcvtI2FCoreCols<F> = buf.as_mut_slice().borrow_mut();
        fill_fcvt_i2f_witness(row, a_bits, is_wu, mode, &chip);
        buf
    }

    fn eval(buf: &[F]) -> NumericBuilder<F> {
        let air = FcvtI2FCoreAir::new(VariableRangeCheckerBus::new(0, 16), FpOpcode::CLASS_OFFSET);
        let mut b = NumericBuilder::new(vec![]);
        VmCoreAir::<NumericBuilder<F>, TestI>::eval(&air, &mut b, buf, F::ZERO);
        b
    }

    fn all_modes() -> impl Iterator<Item = (bool, RoundingMode)> {
        [false, true]
            .into_iter()
            .flat_map(|is_wu| RoundingMode::ALL.into_iter().map(move |mode| (is_wu, mode)))
    }

    /// Exact (p <= 23), tie, round-up/down, carry-into-exponent, and
    /// sign-boundary inputs.
    const CASES: [u32; 12] = [
        0x0000_0000, // zero
        0x0000_00FF, // exact
        0x0100_0001, // 2^24 + 1 (tie)
        0x0100_0003, // 2^24 + 3 (discarded > 1/2)
        0x0100_0002, // 2^24 + 2 (exact)
        0xFEFF_FFFF, // -(2^24 + 1)
        0x7FFF_FFFF, // i32::MAX (carry into the exponent on round-up)
        0x8000_0000, // i32::MIN (exact 2^31)
        0x8000_0001, // i32::MIN + 1 (rounds) / 2^31 + 1 as u32
        0xFFFF_FFFF, // -1 / u32::MAX (carry into the exponent on round-up)
        0xFFFF_FF00, // u32::MAX - 255 (exact)
        0x0080_0001, // 2^23 + 1 (exact)
    ];

    #[test]
    fn honest_rows_pass() {
        for (bits, is_wu) in [
            (42u32, false),
            (0x01000001, false), // 2^24 + 1 (tie -> even)
            (0x01000003, false), // 2^24 + 3 (round up)
            (0x80000000, false), // i32::MIN
            (0xFFFFFFFF, true),  // u32::MAX
            (0x7FFFFFFF, false),
            (0u32, false), // zero
            (0x40000000, true),
        ] {
            for is_wu in [is_wu, !is_wu] {
                let buf = row(bits, is_wu, RoundingMode::Rne);
                assert!(
                    eval(&buf).ok(),
                    "fcvt_i2f a={bits:#x} wu={is_wu}: {:?}",
                    eval(&buf).failures
                );
            }
        }
    }

    #[test]
    fn honest_rows_pass_all_modes() {
        for bits in CASES {
            for (is_wu, mode) in all_modes() {
                let buf = row(bits, is_wu, mode);
                let b = eval(&buf);
                assert!(
                    b.ok(),
                    "fcvt_i2f a={bits:#x} wu={is_wu} {mode:?}: {:?}",
                    b.failures
                );
            }
        }
    }

    /// Witness bytes must agree with the native reference for every mode, on
    /// boundary-heavy and random inputs.
    #[test]
    fn witness_matches_reference_all_modes() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as u32
        };
        let mut inputs: Vec<u32> = CASES.to_vec();
        // Values around the rounding boundaries 2^23 / 2^24 / 2^31 / 2^32 and
        // near ties, plus fully random ones.
        for base in [1u32 << 23, 1 << 24, 1 << 25, 1 << 30, 1 << 31] {
            for d in [-3i64, -2, -1, 0, 1, 2, 3] {
                inputs.push((base as i64 + d) as u32);
                inputs.push((-(base as i64 + d)) as u32);
            }
        }
        for _ in 0..400 {
            inputs.push(next());
        }
        let chip = Arc::new(VariableRangeCheckerChip::new(VariableRangeCheckerBus::new(
            0, 16,
        )));
        for bits in inputs {
            for (is_wu, mode) in all_modes() {
                let mut buf = vec![F::ZERO; FcvtI2FCoreCols::<F>::width()];
                let r: &mut FcvtI2FCoreCols<F> = buf.as_mut_slice().borrow_mut();
                fill_fcvt_i2f_witness(r, bits, is_wu, mode, &chip);
                let want = fcvt_i2f_result(bits, is_wu, mode);
                let got = u32::from_le_bytes(core::array::from_fn(|i| {
                    r.result[i].as_canonical_u32() as u8
                }));
                assert_eq!(got, want, "a={bits:#x} wu={is_wu} {mode:?}");
                assert!(eval(&buf).ok(), "a={bits:#x} wu={is_wu} {mode:?}");
            }
        }
    }

    #[test]
    fn zero_padding_row_passes() {
        let mut buf = vec![F::ZERO; FcvtI2FCoreCols::<F>::width()];
        let row: &mut FcvtI2FCoreCols<F> = buf.as_mut_slice().borrow_mut();
        row.is_valid = F::ZERO;
        assert!(eval(&buf).ok());
    }

    #[test]
    fn corrupt_result_byte_rejected() {
        let mut buf = row(42, false, RoundingMode::Rne);
        let row: &mut FcvtI2FCoreCols<F> = buf.as_mut_slice().borrow_mut();
        row.result[0] += F::ONE;
        assert!(!eval(&buf).ok(), "corrupting a result byte must fail");
    }

    /// A mode flag flipped on its own breaks the one-hot / opcode pin.
    #[test]
    fn corrupt_mode_flag_rejected() {
        for (is_wu, mode) in all_modes() {
            let buf = row(0x0100_0001, is_wu, mode);
            for flag in ["rne_flag", "rtz_flag", "rdn_flag", "rup_flag", "rmm_flag"] {
                let mut bad = buf.clone();
                let r: &mut FcvtI2FCoreCols<F> = bad.as_mut_slice().borrow_mut();
                match flag {
                    "rne_flag" => r.rne_flag = F::ONE - r.rne_flag,
                    "rtz_flag" => r.rtz_flag = F::ONE - r.rtz_flag,
                    "rdn_flag" => r.rdn_flag = F::ONE - r.rdn_flag,
                    "rup_flag" => r.rup_flag = F::ONE - r.rup_flag,
                    _ => r.rmm_flag = F::ONE - r.rmm_flag,
                }
                let b = eval(&bad);
                assert!(!b.ok(), "{mode:?} wu={is_wu}: flipping {flag} must fail");
            }
        }
    }

    /// `round_up` is pinned on every nonzero-input row (±1 must fail).
    #[test]
    fn corrupt_round_up_rejected() {
        for bits in [
            0x0100_0001u32,
            0x0100_0003,
            0x7FFF_FFFF,
            0x8000_0001,
            0xFFFF_FFFF,
        ] {
            for (is_wu, mode) in all_modes() {
                let buf = row(bits, is_wu, mode);
                for delta in [F::ONE, F::NEG_ONE] {
                    let mut bad = buf.clone();
                    let br: &mut FcvtI2FCoreCols<F> = bad.as_mut_slice().borrow_mut();
                    br.round_up += delta;
                    let b = eval(&bad);
                    assert!(
                        !b.ok(),
                        "a={bits:#x} wu={is_wu} {mode:?}: round_up += {delta:?} must fail"
                    );
                }
            }
        }
    }

    /// Result bytes + routing selectors must be pinned.
    #[test]
    fn corruption_sweep_pins_result() {
        use crate::test_utils::assert_columns_constrained;
        let names = FcvtI2FCoreCols::<F>::struct_reflection().unwrap_or_default();
        let eval_full = |b: &mut NumericBuilder<F>, cols: &[F]| {
            VmCoreAir::<NumericBuilder<F>, TestI>::eval(
                &FcvtI2FCoreAir::new(VariableRangeCheckerBus::new(0, 16), FpOpcode::CLASS_OFFSET),
                b,
                cols,
                F::ZERO,
            );
        };
        for (bits, is_wu) in [
            (42u32, false),
            (0x01000001, false),
            (0x80000000, false),
            (0xFFFFFFFF, true),
            (0u32, false),
        ] {
            for (_, mode) in all_modes().filter(|&(wu, _)| wu == is_wu) {
                let buf = row(bits, is_wu, mode);
                assert!(eval(&buf).ok(), "honest fcvt_i2f failed");
                let mut pinned = vec![
                    "result__0",
                    "result__1",
                    "result__2",
                    "result__3",
                    "a_sign",
                    "rne_flag",
                    "rtz_flag",
                    "rdn_flag",
                    "rup_flag",
                    "rmm_flag",
                ];
                if bits != 0 {
                    pinned.push("round_up");
                    pinned.push("inexact");
                    pinned.push("rne_round");
                    pinned.push("shrn__guard");
                    pinned.push("shrn__sticky");
                }
                assert_columns_constrained(
                    &buf,
                    eval_full,
                    &names,
                    &pinned,
                    &format!("fcvt_i2f a={bits:#x} wu={is_wu} {mode:?}"),
                );
            }
        }
    }
}
